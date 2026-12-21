#include <shelf/models/mistral5/ops.h>

#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/optimized/linear/bf16.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_half.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/lm_head_int8.h>
#include <shelf/kernels/optimized/linear/mxfp8.h>
#include <shelf/kernels/optimized/sampling_rng.h>
#include <shelf/quantization/exl3/exl3_int8.h>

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

template <bool kHasWrite, bool kHasPeer, bool kHasRead2, std::uint32_t kFixedStreams>
__global__ void __launch_bounds__(256) mistral5_wr_write_fused_read_rms_vec4_kernel(
    float* __restrict__ residual_streams,
    const bf16_t* __restrict__ update,
    const bf16_t* __restrict__ peer_update,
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

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t nstreams = kFixedStreams != 0u ? kFixedStreams : num_streams;
    if (tid < nstreams && tid < 8u) {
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

    const std::uint32_t vec_dim = dim >> 2u;
    float4* rs_v = reinterpret_cast<float4*>(
        residual_streams + static_cast<std::size_t>(row) * nstreams * dim);
    const uint2* upd_v = kHasWrite
        ? reinterpret_cast<const uint2*>(update + static_cast<std::size_t>(row) * dim)
        : nullptr;
    const uint2* peer_v = (kHasWrite && kHasPeer)
        ? reinterpret_cast<const uint2*>(peer_update + static_cast<std::size_t>(row) * dim)
        : nullptr;
    const uint2* ext_v = (kHasWrite && extra_update != nullptr)
        ? reinterpret_cast<const uint2*>(extra_update + static_cast<std::size_t>(row) * dim)
        : nullptr;

    uint2 reg_x1[4];
    uint2 reg_x2[kHasRead2 ? 4u : 1u];
    float sum_sq1 = 0.0f;
    float sum_sq2 = 0.0f;
    #pragma unroll
    for (std::uint32_t it = 0u; it < 4u; ++it) {
        const std::uint32_t v = it * 256u + tid;
        if (v < vec_dim) {
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            if constexpr (kHasWrite) {
                const uint2 ur = upd_v[v];
                u0 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(ur.x & 0xffffu)});
                u1 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(ur.x >> 16u)});
                u2 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(ur.y & 0xffffu)});
                u3 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(ur.y >> 16u)});
                if constexpr (kHasPeer) {
                    const uint2 pr = peer_v[v];
                    u0 = bf16_to_f32_dev(f32_to_bf16_dev(u0 + bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(pr.x & 0xffffu)})));
                    u1 = bf16_to_f32_dev(f32_to_bf16_dev(u1 + bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(pr.x >> 16u)})));
                    u2 = bf16_to_f32_dev(f32_to_bf16_dev(u2 + bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(pr.y & 0xffffu)})));
                    u3 = bf16_to_f32_dev(f32_to_bf16_dev(u3 + bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(pr.y >> 16u)})));
                }
                if (ext_v != nullptr) {
                    const uint2 er = ext_v[v];
                    u0 = bf16_to_f32_dev(f32_to_bf16_dev(u0 + bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(er.x & 0xffffu)})));
                    u1 = bf16_to_f32_dev(f32_to_bf16_dev(u1 + bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(er.x >> 16u)})));
                    u2 = bf16_to_f32_dev(f32_to_bf16_dev(u2 + bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(er.y & 0xffffu)})));
                    u3 = bf16_to_f32_dev(f32_to_bf16_dev(u3 + bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(er.y >> 16u)})));
                }
            }
            float m1x = 0.0f, m1y = 0.0f, m1z = 0.0f, m1w = 0.0f;
            float m2x = 0.0f, m2y = 0.0f, m2z = 0.0f, m2w = 0.0f;
            auto body_s = [&](std::uint32_t s) {
                const std::size_t idx = static_cast<std::size_t>(s) * vec_dim + v;
                float4 r = rs_v[idx];
                if constexpr (kHasWrite) {
                    const float ret = s_ret[s];
                    const float wr = s_write[s];
                    r.x = fmaf(r.x, ret, u0 * wr);
                    r.y = fmaf(r.y, ret, u1 * wr);
                    r.z = fmaf(r.z, ret, u2 * wr);
                    r.w = fmaf(r.w, ret, u3 * wr);
                    rs_v[idx] = r;
                }
                const float r1s = s_r1[s];
                m1x = fmaf(r1s, r.x, m1x);
                m1y = fmaf(r1s, r.y, m1y);
                m1z = fmaf(r1s, r.z, m1z);
                m1w = fmaf(r1s, r.w, m1w);
                if constexpr (kHasRead2) {
                    const float r2s = s_r2[s];
                    m2x = fmaf(r2s, r.x, m2x);
                    m2y = fmaf(r2s, r.y, m2y);
                    m2z = fmaf(r2s, r.z, m2z);
                    m2w = fmaf(r2s, r.w, m2w);
                }
            };
            if constexpr (kFixedStreams != 0u) {
                #pragma unroll
                for (std::uint32_t s = 0u; s < kFixedStreams; ++s) body_s(s);
            } else {
                for (std::uint32_t s = 0u; s < nstreams; ++s) body_s(s);
            }

            const bf16_t b10 = f32_to_bf16_dev(m1x);
            const bf16_t b11 = f32_to_bf16_dev(m1y);
            const bf16_t b12 = f32_to_bf16_dev(m1z);
            const bf16_t b13 = f32_to_bf16_dev(m1w);
            const float x10 = bf16_to_f32_dev(b10);
            const float x11 = bf16_to_f32_dev(b11);
            const float x12 = bf16_to_f32_dev(b12);
            const float x13 = bf16_to_f32_dev(b13);
            sum_sq1 = fmaf(x10, x10, sum_sq1);
            sum_sq1 = fmaf(x11, x11, sum_sq1);
            sum_sq1 = fmaf(x12, x12, sum_sq1);
            sum_sq1 = fmaf(x13, x13, sum_sq1);
            reg_x1[it] = make_uint2(
                static_cast<std::uint32_t>(b10.data) | (static_cast<std::uint32_t>(b11.data) << 16u),
                static_cast<std::uint32_t>(b12.data) | (static_cast<std::uint32_t>(b13.data) << 16u));

            if constexpr (kHasRead2) {
                const bf16_t b20 = f32_to_bf16_dev(m2x);
                const bf16_t b21 = f32_to_bf16_dev(m2y);
                const bf16_t b22 = f32_to_bf16_dev(m2z);
                const bf16_t b23 = f32_to_bf16_dev(m2w);
                const float x20 = bf16_to_f32_dev(b20);
                const float x21 = bf16_to_f32_dev(b21);
                const float x22 = bf16_to_f32_dev(b22);
                const float x23 = bf16_to_f32_dev(b23);
                sum_sq2 = fmaf(x20, x20, sum_sq2);
                sum_sq2 = fmaf(x21, x21, sum_sq2);
                sum_sq2 = fmaf(x22, x22, sum_sq2);
                sum_sq2 = fmaf(x23, x23, sum_sq2);
                reg_x2[it] = make_uint2(
                    static_cast<std::uint32_t>(b20.data) | (static_cast<std::uint32_t>(b21.data) << 16u),
                    static_cast<std::uint32_t>(b22.data) | (static_cast<std::uint32_t>(b23.data) << 16u));
            }
        } else {
            reg_x1[it] = make_uint2(0u, 0u);
            if constexpr (kHasRead2) {
                reg_x2[it] = make_uint2(0u, 0u);
            }
        }
    }

    const float inv_rms1 = rsqrtf(block256_sum(sum_sq1, s_reduce) / static_cast<float>(dim) + eps);
    float inv_rms2 = 0.0f;
    if constexpr (kHasRead2) {
        __syncthreads();
        inv_rms2 = rsqrtf(block256_sum(sum_sq2, s_reduce) / static_cast<float>(dim) + eps);
    }

    const uint2* nw1_v = reinterpret_cast<const uint2*>(norm1_weight);
    uint2* dst1_v = reinterpret_cast<uint2*>(read1_out + static_cast<std::size_t>(row) * dim);
    const uint2* nw2_v = kHasRead2 ? reinterpret_cast<const uint2*>(norm2_weight) : nullptr;
    uint2* dst2_v = kHasRead2 ? reinterpret_cast<uint2*>(read2_out + static_cast<std::size_t>(row) * dim) : nullptr;

    #pragma unroll
    for (std::uint32_t it = 0u; it < 4u; ++it) {
        const std::uint32_t v = it * 256u + tid;
        if (v < vec_dim) {
            const uint2 rx1 = reg_x1[it];
            const uint2 w1 = nw1_v[v];
            const std::uint32_t o10 = f32_to_bf16_dev(
                bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(rx1.x & 0xffffu)}) * inv_rms1 *
                bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(w1.x & 0xffffu)})).data;
            const std::uint32_t o11 = f32_to_bf16_dev(
                bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(rx1.x >> 16u)}) * inv_rms1 *
                bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(w1.x >> 16u)})).data;
            const std::uint32_t o12 = f32_to_bf16_dev(
                bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(rx1.y & 0xffffu)}) * inv_rms1 *
                bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(w1.y & 0xffffu)})).data;
            const std::uint32_t o13 = f32_to_bf16_dev(
                bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(rx1.y >> 16u)}) * inv_rms1 *
                bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(w1.y >> 16u)})).data;
            dst1_v[v] = make_uint2(o10 | (o11 << 16u), o12 | (o13 << 16u));

            if constexpr (kHasRead2) {
                const uint2 rx2 = reg_x2[it];
                const uint2 w2 = nw2_v[v];
                const std::uint32_t o20 = f32_to_bf16_dev(
                    bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(rx2.x & 0xffffu)}) * inv_rms2 *
                    bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(w2.x & 0xffffu)})).data;
                const std::uint32_t o21 = f32_to_bf16_dev(
                    bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(rx2.x >> 16u)}) * inv_rms2 *
                    bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(w2.x >> 16u)})).data;
                const std::uint32_t o22 = f32_to_bf16_dev(
                    bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(rx2.y & 0xffffu)}) * inv_rms2 *
                    bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(w2.y & 0xffffu)})).data;
                const std::uint32_t o23 = f32_to_bf16_dev(
                    bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(rx2.y >> 16u)}) * inv_rms2 *
                    bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(w2.y >> 16u)})).data;
                dst2_v[v] = make_uint2(o20 | (o21 << 16u), o22 | (o23 << 16u));
            }
        }
    }
}

template <bool kHasWrite, bool kHasRead2, bool kUseLds>
__global__ void __launch_bounds__(256) mistral5_wr_write_fused_read_rms_kernel(
    float* __restrict__ residual_streams,
    const bf16_t* __restrict__ update,
    const bf16_t* __restrict__ peer_update,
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
    const bf16_t* peer_row = (kHasWrite && peer_update != nullptr)
        ? (peer_update + static_cast<std::size_t>(row) * dim)
        : nullptr;
    const bf16_t* ext_row = (kHasWrite && extra_update != nullptr)
        ? (extra_update + static_cast<std::size_t>(row) * dim)
        : nullptr;

    float sum_sq1 = 0.0f;
    float sum_sq2 = 0.0f;
    for (std::uint32_t d = tid; d < dim; d += 256u) {
        float u = 0.0f;
        if constexpr (kHasWrite) {
            u = bf16_to_f32_dev(upd_row[d]);
            if (peer_row != nullptr) {
                u = bf16_to_f32_dev(f32_to_bf16_dev(u + bf16_to_f32_dev(peer_row[d])));
            }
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

using short8_t = short __attribute__((ext_vector_type(8)));
using float8_t = float __attribute__((ext_vector_type(8)));

template <std::uint32_t kBM, std::uint32_t kBN, std::uint32_t kWM, std::uint32_t kWN, bool kOutF32>
__global__ void __launch_bounds__(kWM * kWN * 32u) mistral5_bf16_wmma_tiled_kernel(
    const bf16_t* __restrict__ weight,
    const bf16_t* __restrict__ input,
    void* __restrict__ output,
    std::uint32_t rows,
    std::uint32_t out_features,
    std::uint32_t k) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr std::uint32_t kThreads = kWM * kWN * 32u;
    constexpr std::uint32_t kMT = (kBM / kWM) / 16u;
    constexpr std::uint32_t kNT = (kBN / kWN) / 16u;
    constexpr std::uint32_t kLoadRows = kThreads / 4u;
    constexpr std::uint32_t kAPasses = kBM / kLoadRows;
    constexpr std::uint32_t kBPasses = kBN / kLoadRows;

    __shared__ __align__(16) uint4 sA[kBM][4u];
    __shared__ __align__(16) uint4 sB[kBN][4u];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;
    const std::uint32_t wm = wave / kWN;
    const std::uint32_t wn = wave - wm * kWN;

    const std::uint32_t n_base = blockIdx.x * kBN;
    const std::uint32_t m_base = blockIdx.y * kBM;
    if (n_base >= out_features || m_base >= rows) return;

    const std::uint32_t load_r = tid >> 2u;
    const std::uint32_t load_c = tid & 3u;
    const std::uint32_t k_u4 = k >> 3u;

    float8_t acc[kMT][kNT];
    #pragma unroll
    for (std::uint32_t mt = 0u; mt < kMT; ++mt) {
        #pragma unroll
        for (std::uint32_t nt = 0u; nt < kNT; ++nt) {
            acc[mt][nt] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const uint4* x_u4 = reinterpret_cast<const uint4*>(input);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight);
    const std::uint32_t k_tiles = k >> 5u;

    uint4 a_reg[kAPasses];
    uint4 b_reg[kBPasses];

    auto prefetch_tile = [&](std::uint32_t kt) {
        const std::uint32_t kc = kt * 4u + load_c;
        #pragma unroll
        for (std::uint32_t p = 0u; p < kAPasses; ++p) {
            const std::uint32_t gm = m_base + p * kLoadRows + load_r;
            a_reg[p] = (gm < rows)
                ? x_u4[static_cast<std::size_t>(gm) * k_u4 + kc]
                : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (std::uint32_t p = 0u; p < kBPasses; ++p) {
            const std::uint32_t gn = n_base + p * kLoadRows + load_r;
            b_reg[p] = (gn < out_features)
                ? w_u4[static_cast<std::size_t>(gn) * k_u4 + kc]
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_tile = [&]() {
        #pragma unroll
        for (std::uint32_t p = 0u; p < kAPasses; ++p) {
            const std::uint32_t r = p * kLoadRows + load_r;
            sA[r][load_c ^ (r & 3u)] = a_reg[p];
        }
        #pragma unroll
        for (std::uint32_t p = 0u; p < kBPasses; ++p) {
            const std::uint32_t r = p * kLoadRows + load_r;
            sB[r][load_c ^ (r & 3u)] = b_reg[p];
        }
    };

    prefetch_tile(0u);
    store_tile();
    __syncthreads();

    for (std::uint32_t kt = 0u; kt < k_tiles; ++kt) {
        if (kt + 1u < k_tiles) {
            prefetch_tile(kt + 1u);
        }
        #pragma unroll
        for (std::uint32_t ks = 0u; ks < 2u; ++ks) {
            const std::uint32_t c_idx = (ks * 2u + k_half) ^ (lane_lo & 3u);
            short8_t af[kMT];
            short8_t bf[kNT];
            #pragma unroll
            for (std::uint32_t mt = 0u; mt < kMT; ++mt) {
                af[mt] = __builtin_bit_cast(short8_t, sA[wm * (kMT * 16u) + mt * 16u + lane_lo][c_idx]);
            }
            #pragma unroll
            for (std::uint32_t nt = 0u; nt < kNT; ++nt) {
                bf[nt] = __builtin_bit_cast(short8_t, sB[wn * (kNT * 16u) + nt * 16u + lane_lo][c_idx]);
            }
            #pragma unroll
            for (std::uint32_t mt = 0u; mt < kMT; ++mt) {
                #pragma unroll
                for (std::uint32_t nt = 0u; nt < kNT; ++nt) {
                    acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        af[mt], bf[nt], acc[mt][nt]);
                }
            }
        }
        if (kt + 1u < k_tiles) {
            __syncthreads();
            store_tile();
            __syncthreads();
        }
    }

    #pragma unroll
    for (std::uint32_t mt = 0u; mt < kMT; ++mt) {
        const std::uint32_t m_tile_base = m_base + wm * (kMT * 16u) + mt * 16u + 8u * k_half;
        #pragma unroll
        for (std::uint32_t nt = 0u; nt < kNT; ++nt) {
            const std::uint32_t gn = n_base + wn * (kNT * 16u) + nt * 16u + lane_lo;
            if (gn >= out_features) continue;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                const std::uint32_t gm = m_tile_base + e;
                if (gm >= rows) continue;
                const std::size_t out_idx = static_cast<std::size_t>(gm) * out_features + gn;
                if constexpr (kOutF32) {
                    static_cast<float*>(output)[out_idx] = acc[mt][nt][e];
                } else {
                    static_cast<bf16_t*>(output)[out_idx] = f32_to_bf16_dev(acc[mt][nt][e]);
                }
            }
        }
    }
#else
    (void)weight; (void)input; (void)output; (void)rows; (void)out_features; (void)k;
#endif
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

__device__ __forceinline__ bool mistral5_argmax_better(
    float av, std::int32_t ai, float bv, std::int32_t bi) {
    if (ai < 0) return false;
    if (bi < 0) return true;
    return av > bv || (av == bv && ai < bi);
}

__global__ void __launch_bounds__(256) mistral5_argmax_f32_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    std::int32_t* __restrict__ part_ids,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    std::uint32_t chunks) {
    __shared__ float s_val[8];
    __shared__ std::int32_t s_id[8];

    const std::uint32_t chunk = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t per = (local_vocab + chunks - 1u) / chunks;
    const std::uint32_t start = chunk * per;
    const std::uint32_t end = (start + per < local_vocab) ? (start + per) : local_vocab;
    const float* row_ptr = logits + static_cast<std::size_t>(row) * local_vocab;

    const float neg_inf = -__uint_as_float(0x7f800000u);
    float best_v = neg_inf;
    std::int32_t best_i = -1;
    for (std::uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        const float raw = row_ptr[i];
        if (raw == neg_inf) continue;
        const float v = isfinite(raw) ? raw : __uint_as_float(0x7f800000u);
        const std::int32_t gi = static_cast<std::int32_t>(vocab_offset + i);
        if (mistral5_argmax_better(v, gi, best_v, best_i)) {
            best_v = v;
            best_i = gi;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const std::int32_t oi = __shfl_xor(best_i, off, 32);
        if (mistral5_argmax_better(ov, oi, best_v, best_i)) {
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
        best_v = (lane < 8u) ? s_val[lane] : neg_inf;
        best_i = (lane < 8u) ? s_id[lane] : -1;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const std::int32_t oi = __shfl_xor(best_i, off, 32);
            if (mistral5_argmax_better(ov, oi, best_v, best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            const std::size_t idx = static_cast<std::size_t>(row) * chunks + chunk;
            part_vals[idx] = best_v;
            part_ids[idx] = best_i;
        }
    }
}

__global__ void __launch_bounds__(64) mistral5_argmax_f32_stage2_kernel(
    const float* __restrict__ part_vals,
    const std::int32_t* __restrict__ part_ids,
    float* __restrict__ out_vals,
    std::int32_t* __restrict__ out_ids,
    std::uint32_t chunks) {
    __shared__ float s_val[2];
    __shared__ std::int32_t s_id[2];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const float neg_inf = -__uint_as_float(0x7f800000u);

    float best_v = neg_inf;
    std::int32_t best_i = -1;
    if (tid < chunks) {
        const std::size_t idx = static_cast<std::size_t>(row) * chunks + tid;
        best_v = part_vals[idx];
        best_i = part_ids[idx];
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const std::int32_t oi = __shfl_xor(best_i, off, 32);
        if (mistral5_argmax_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_val[wid] = best_v;
        s_id[wid] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        best_v = s_val[0];
        best_i = s_id[0];
        if (mistral5_argmax_better(s_val[1], s_id[1], best_v, best_i)) {
            best_v = s_val[1];
            best_i = s_id[1];
        }
        out_vals[row] = best_v;
        out_ids[row] = best_i;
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

    const float neg_inf = -__uint_as_float(0x7f800000u);
    float best_v = neg_inf;
    std::int32_t best_i = -1;
    for (std::uint32_t i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        const float raw = row_ptr[i];
        if (raw == neg_inf) continue;
        const float v = isfinite(raw) ? raw : __uint_as_float(0x7f800000u);
        const std::int32_t gi = static_cast<std::int32_t>(vocab_offset + i);
        if (mistral5_argmax_better(v, gi, best_v, best_i)) {
            best_v = v;
            best_i = gi;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const std::int32_t oi = __shfl_xor(best_i, off, 32);
        if (mistral5_argmax_better(ov, oi, best_v, best_i)) {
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
        best_v = (lane < 8u) ? s_val[lane] : neg_inf;
        best_i = (lane < 8u) ? s_id[lane] : -1;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const std::int32_t oi = __shfl_xor(best_i, off, 32);
            if (mistral5_argmax_better(ov, oi, best_v, best_i)) {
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

__device__ __forceinline__ bool gumbel_cand_better(
    float av, std::int32_t ai, float bv, std::int32_t bi) {
    if (ai < 0) return false;
    if (bi < 0) return true;
    return av > bv || (av == bv && ai < bi);
}

__global__ void __launch_bounds__(256) mistral5_row_max_validate_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_max,
    std::int32_t* __restrict__ out_status,
    std::uint32_t local_vocab) {
    __shared__ float s_max[8];
    __shared__ std::int32_t s_fin[8];
    __shared__ std::int32_t s_bad[8];

    const std::uint32_t row = blockIdx.x;
    const float* row_ptr = logits + static_cast<std::size_t>(row) * local_vocab;

    float max_v = -3.402823466e+38f;
    std::int32_t has_fin = 0;
    std::int32_t has_bad = 0;
    for (std::uint32_t i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        const float v = row_ptr[i];
        if (isnan(v) || (isinf(v) && v > 0.0f)) {
            has_bad = 1;
        } else if (isfinite(v)) {
            if (!has_fin || v > max_v) {
                max_v = v;
                has_fin = 1;
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(max_v, off, 32);
        const std::int32_t ofin = __shfl_xor(has_fin, off, 32);
        const std::int32_t obad = __shfl_xor(has_bad, off, 32);
        has_bad |= obad;
        if (ofin && (!has_fin || ov > max_v)) {
            max_v = ov;
            has_fin = 1;
        }
    }
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        s_max[wid] = max_v;
        s_fin[wid] = has_fin;
        s_bad[wid] = has_bad;
    }
    __syncthreads();
    if (wid == 0u) {
        max_v = (lane < 8u) ? s_max[lane] : -3.402823466e+38f;
        has_fin = (lane < 8u) ? s_fin[lane] : 0;
        has_bad = (lane < 8u) ? s_bad[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(max_v, off, 32);
            const std::int32_t ofin = __shfl_xor(has_fin, off, 32);
            const std::int32_t obad = __shfl_xor(has_bad, off, 32);
            has_bad |= obad;
            if (ofin && (!has_fin || ov > max_v)) {
                max_v = ov;
                has_fin = 1;
            }
        }
        if (lane == 0u) {
            out_max[row] = max_v;
            out_status[row] = has_bad ? -1 : (has_fin ? 1 : 0);
        }
    }
}

__global__ void __launch_bounds__(256) mistral5_gumbel_coupled_sample_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    std::int32_t* __restrict__ out_ids,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    GumbelCoupledBatchParams params) {
    __shared__ float s_val[8];
    __shared__ std::int32_t s_id[8];

    const std::uint32_t row = blockIdx.x;
    const float* row_ptr = logits + static_cast<std::size_t>(row) * local_vocab;

    const float lmax = params.lmax[row];
    const float temp = params.temperature[row];
    const float min_delta = params.min_delta[row];
    const std::uint64_t seed = params.seed[row];
    const std::uint64_t sidx = params.sample_index[row];

    float best_v = -3.402823466e+38f;
    std::int32_t best_i = -1;

    if (temp <= 0.0f) {
        for (std::uint32_t i = threadIdx.x; i < local_vocab; i += blockDim.x) {
            const float v = row_ptr[i];
            if (!isfinite(v)) continue;
            const std::int32_t gi = static_cast<std::int32_t>(vocab_offset + i);
            if (gumbel_cand_better(v, gi, best_v, best_i)) {
                best_v = v;
                best_i = gi;
            }
        }
    } else {
        for (std::uint32_t i = threadIdx.x; i < local_vocab; i += blockDim.x) {
            const float v = row_ptr[i];
            if (!isfinite(v)) continue;
            if (v - lmax < min_delta) continue;
            const std::uint32_t g_u = vocab_offset + i;
            const std::int32_t gi = static_cast<std::int32_t>(g_u);
            const float u = ::shelf::kernel::sampling_uniform(
                seed, sidx, 0u, static_cast<std::uint64_t>(g_u));
            const float score = ((v - lmax) / temp) + ::shelf::kernel::sampling_gumbel(u);
            if (gumbel_cand_better(score, gi, best_v, best_i)) {
                best_v = score;
                best_i = gi;
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const std::int32_t oi = __shfl_xor(best_i, off, 32);
        if (gumbel_cand_better(ov, oi, best_v, best_i)) {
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
        best_i = (lane < 8u) ? s_id[lane] : -1;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const std::int32_t oi = __shfl_xor(best_i, off, 32);
            if (gumbel_cand_better(ov, oi, best_v, best_i)) {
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

__global__ void __launch_bounds__(256) mistral5_row_max_validate_f32_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_max,
    std::int32_t* __restrict__ part_status,
    std::uint32_t local_vocab,
    std::uint32_t chunks) {
    __shared__ float s_max[8];
    __shared__ std::int32_t s_fin[8];
    __shared__ std::int32_t s_bad[8];

    const std::uint32_t chunk = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t per = (local_vocab + chunks - 1u) / chunks;
    const std::uint32_t start = chunk * per;
    const std::uint32_t end = (start + per < local_vocab) ? (start + per) : local_vocab;
    const float* row_ptr = logits + static_cast<std::size_t>(row) * local_vocab;

    float max_v = -3.402823466e+38f;
    std::int32_t has_fin = 0;
    std::int32_t has_bad = 0;
    for (std::uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        const float v = row_ptr[i];
        if (isnan(v) || (isinf(v) && v > 0.0f)) {
            has_bad = 1;
        } else if (isfinite(v)) {
            if (!has_fin || v > max_v) {
                max_v = v;
                has_fin = 1;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(max_v, off, 32);
        const std::int32_t ofin = __shfl_xor(has_fin, off, 32);
        has_bad |= __shfl_xor(has_bad, off, 32);
        if (ofin && (!has_fin || ov > max_v)) {
            max_v = ov;
            has_fin = 1;
        }
    }
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        s_max[wid] = max_v;
        s_fin[wid] = has_fin;
        s_bad[wid] = has_bad;
    }
    __syncthreads();
    if (wid == 0u) {
        max_v = (lane < 8u) ? s_max[lane] : -3.402823466e+38f;
        has_fin = (lane < 8u) ? s_fin[lane] : 0;
        has_bad = (lane < 8u) ? s_bad[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(max_v, off, 32);
            const std::int32_t ofin = __shfl_xor(has_fin, off, 32);
            has_bad |= __shfl_xor(has_bad, off, 32);
            if (ofin && (!has_fin || ov > max_v)) {
                max_v = ov;
                has_fin = 1;
            }
        }
        if (lane == 0u) {
            const std::size_t idx = static_cast<std::size_t>(row) * chunks + chunk;
            part_max[idx] = max_v;
            part_status[idx] = has_bad ? -1 : (has_fin ? 1 : 0);
        }
    }
}

__global__ void __launch_bounds__(64) mistral5_row_max_validate_f32_stage2_kernel(
    const float* __restrict__ part_max,
    const std::int32_t* __restrict__ part_status,
    float* __restrict__ out_max,
    std::int32_t* __restrict__ out_status,
    std::uint32_t chunks) {
    __shared__ float s_max[2];
    __shared__ std::int32_t s_fin[2];
    __shared__ std::int32_t s_bad[2];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    float max_v = -3.402823466e+38f;
    std::int32_t has_fin = 0;
    std::int32_t has_bad = 0;
    if (tid < chunks) {
        const std::size_t idx = static_cast<std::size_t>(row) * chunks + tid;
        const std::int32_t st = part_status[idx];
        if (st < 0) has_bad = 1;
        else if (st > 0) {
            max_v = part_max[idx];
            has_fin = 1;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(max_v, off, 32);
        const std::int32_t ofin = __shfl_xor(has_fin, off, 32);
        has_bad |= __shfl_xor(has_bad, off, 32);
        if (ofin && (!has_fin || ov > max_v)) {
            max_v = ov;
            has_fin = 1;
        }
    }
    if (lane == 0u) {
        s_max[wid] = max_v;
        s_fin[wid] = has_fin;
        s_bad[wid] = has_bad;
    }
    __syncthreads();
    if (tid == 0u) {
        max_v = s_max[0];
        has_fin = s_fin[0];
        has_bad = s_bad[0] | s_bad[1];
        if (s_fin[1] && (!has_fin || s_max[1] > max_v)) {
            max_v = s_max[1];
            has_fin = 1;
        }
        out_max[row] = max_v;
        out_status[row] = has_bad ? -1 : (has_fin ? 1 : 0);
    }
}

__global__ void __launch_bounds__(256) mistral5_gumbel_coupled_sample_f32_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    std::int32_t* __restrict__ part_ids,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    std::uint32_t chunks,
    GumbelCoupledBatchParams params) {
    __shared__ float s_val[8];
    __shared__ std::int32_t s_id[8];

    const std::uint32_t chunk = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t per = (local_vocab + chunks - 1u) / chunks;
    const std::uint32_t start = chunk * per;
    const std::uint32_t end = (start + per < local_vocab) ? (start + per) : local_vocab;
    const float* row_ptr = logits + static_cast<std::size_t>(row) * local_vocab;

    const float lmax = params.lmax[row];
    const float temp = params.temperature[row];
    const float min_delta = params.min_delta[row];
    const std::uint64_t seed = params.seed[row];
    const std::uint64_t sidx = params.sample_index[row];

    float best_v = -3.402823466e+38f;
    std::int32_t best_i = -1;

    if (temp <= 0.0f) {
        for (std::uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
            const float v = row_ptr[i];
            if (!isfinite(v)) continue;
            const std::int32_t gi = static_cast<std::int32_t>(vocab_offset + i);
            if (gumbel_cand_better(v, gi, best_v, best_i)) {
                best_v = v;
                best_i = gi;
            }
        }
    } else {
        const float inv_temp = 1.0f / temp;
        for (std::uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
            const float v = row_ptr[i];
            if (!isfinite(v)) continue;
            if (v - lmax < min_delta) continue;
            const std::uint32_t g_u = vocab_offset + i;
            const std::int32_t gi = static_cast<std::int32_t>(g_u);
            const float u = ::shelf::kernel::sampling_uniform(
                seed, sidx, 0u, static_cast<std::uint64_t>(g_u));
            const float score = ((v - lmax) * inv_temp) + ::shelf::kernel::sampling_gumbel(u);
            if (gumbel_cand_better(score, gi, best_v, best_i)) {
                best_v = score;
                best_i = gi;
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const std::int32_t oi = __shfl_xor(best_i, off, 32);
        if (gumbel_cand_better(ov, oi, best_v, best_i)) {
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
        best_i = (lane < 8u) ? s_id[lane] : -1;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const std::int32_t oi = __shfl_xor(best_i, off, 32);
            if (gumbel_cand_better(ov, oi, best_v, best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            const std::size_t idx = static_cast<std::size_t>(row) * chunks + chunk;
            part_vals[idx] = best_v;
            part_ids[idx] = best_i;
        }
    }
}

__global__ void __launch_bounds__(64) mistral5_gumbel_coupled_sample_f32_stage2_kernel(
    const float* __restrict__ part_vals,
    const std::int32_t* __restrict__ part_ids,
    float* __restrict__ out_vals,
    std::int32_t* __restrict__ out_ids,
    std::uint32_t chunks) {
    __shared__ float s_val[2];
    __shared__ std::int32_t s_id[2];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    float best_v = -3.402823466e+38f;
    std::int32_t best_i = -1;
    if (tid < chunks) {
        const std::size_t idx = static_cast<std::size_t>(row) * chunks + tid;
        best_v = part_vals[idx];
        best_i = part_ids[idx];
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const std::int32_t oi = __shfl_xor(best_i, off, 32);
        if (gumbel_cand_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_val[wid] = best_v;
        s_id[wid] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        best_v = s_val[0];
        best_i = s_id[0];
        if (gumbel_cand_better(s_val[1], s_id[1], best_v, best_i)) {
            best_v = s_val[1];
            best_i = s_id[1];
        }
        out_vals[row] = best_v;
        out_ids[row] = best_i;
    }
}

__device__ __forceinline__ std::uint32_t mistral5_sampling_key(float x) {
    const std::uint32_t bits = x == 0.0f ? 0u : __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
}

__device__ __forceinline__ float mistral5_sampling_key_value(std::uint32_t key) {
    return __uint_as_float((key & 0x80000000u) ? key ^ 0x80000000u : ~key);
}

__device__ __forceinline__ double mistral5_sampling_weight(
    float value, float lmax, float temperature) {
    const double inv_temp = 1.0 / static_cast<double>(temperature);
    return exp(static_cast<double>(value - lmax) * inv_temp);
}

__device__ __forceinline__ double mistral5_sampling_weight_exact(
    float value, float lmax, double inv_temp) {
    const float delta = value - lmax;
    if (delta == 0.0f) return 1.0;
    return exp(static_cast<double>(delta) * inv_temp);
}

__device__ __forceinline__ double mistral5_sampling_weight_fast(
    float value, float lmax, double inv_temp) {
    const float delta = value - lmax;
    if (delta == 0.0f) return 1.0;
    const double scaled = static_cast<double>(delta) * inv_temp;
    if (scaled >= -34.0) return exp(scaled);
    if (scaled >= -56.0) return static_cast<double>(expf(static_cast<float>(scaled)));
    return 0.0;
}

__global__ void __launch_bounds__(256) mistral5_row_max_first_validate_f32_kernel(
    const float* __restrict__ logits,
    RowMaxFirstStatus* __restrict__ out_rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset) {
    __shared__ float s_max[8];
    __shared__ std::int32_t s_id[8];
    __shared__ std::int32_t s_fin[8];
    __shared__ std::int32_t s_bad[8];

    const std::uint32_t row = blockIdx.x;
    const float* row_ptr = logits + static_cast<std::size_t>(row) * local_vocab;

    float max_v = -3.402823466e+38f;
    std::int32_t first_id = -1;
    std::int32_t has_fin = 0;
    std::int32_t has_bad = 0;
    for (std::uint32_t i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        const float v = row_ptr[i];
        if (isnan(v) || (isinf(v) && v > 0.0f)) {
            has_bad = 1;
        } else if (isfinite(v)) {
            const std::int32_t gi = static_cast<std::int32_t>(vocab_offset + i);
            if (!has_fin || v > max_v || (v == max_v && gi < first_id)) {
                max_v = v;
                first_id = gi;
                has_fin = 1;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(max_v, off, 32);
        const std::int32_t oid = __shfl_xor(first_id, off, 32);
        const std::int32_t ofin = __shfl_xor(has_fin, off, 32);
        has_bad |= __shfl_xor(has_bad, off, 32);
        if (ofin && (!has_fin || ov > max_v || (ov == max_v && oid < first_id))) {
            max_v = ov;
            first_id = oid;
            has_fin = 1;
        }
    }
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        s_max[wid] = max_v;
        s_id[wid] = first_id;
        s_fin[wid] = has_fin;
        s_bad[wid] = has_bad;
    }
    __syncthreads();
    if (wid == 0u) {
        max_v = (lane < 8u) ? s_max[lane] : -3.402823466e+38f;
        first_id = (lane < 8u) ? s_id[lane] : -1;
        has_fin = (lane < 8u) ? s_fin[lane] : 0;
        has_bad = (lane < 8u) ? s_bad[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(max_v, off, 32);
            const std::int32_t oid = __shfl_xor(first_id, off, 32);
            const std::int32_t ofin = __shfl_xor(has_fin, off, 32);
            has_bad |= __shfl_xor(has_bad, off, 32);
            if (ofin && (!has_fin || ov > max_v || (ov == max_v && oid < first_id))) {
                max_v = ov;
                first_id = oid;
                has_fin = 1;
            }
        }
        if (lane == 0u) {
            out_rows[row] = RowMaxFirstStatus{
                max_v,
                has_bad ? -1 : (has_fin ? first_id : -1),
                has_bad ? -1 : (has_fin ? 1 : 0)};
        }
    }
}

__global__ void __launch_bounds__(256) mistral5_row_max_first_validate_f32_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_max,
    std::int32_t* __restrict__ part_id,
    std::int32_t* __restrict__ part_status,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    std::uint32_t chunks) {
    __shared__ float s_max[8];
    __shared__ std::int32_t s_id[8];
    __shared__ std::int32_t s_fin[8];
    __shared__ std::int32_t s_bad[8];

    const std::uint32_t chunk = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t per = (local_vocab + chunks - 1u) / chunks;
    const std::uint32_t start = chunk * per;
    const std::uint32_t end = (start + per < local_vocab) ? (start + per) : local_vocab;
    const float* row_ptr = logits + static_cast<std::size_t>(row) * local_vocab;

    float max_v = -3.402823466e+38f;
    std::int32_t first_id = -1;
    std::int32_t has_fin = 0;
    std::int32_t has_bad = 0;
    for (std::uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        const float v = row_ptr[i];
        if (isnan(v) || (isinf(v) && v > 0.0f)) {
            has_bad = 1;
        } else if (isfinite(v)) {
            const std::int32_t gi = static_cast<std::int32_t>(vocab_offset + i);
            if (!has_fin || v > max_v || (v == max_v && gi < first_id)) {
                max_v = v;
                first_id = gi;
                has_fin = 1;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(max_v, off, 32);
        const std::int32_t oid = __shfl_xor(first_id, off, 32);
        const std::int32_t ofin = __shfl_xor(has_fin, off, 32);
        has_bad |= __shfl_xor(has_bad, off, 32);
        if (ofin && (!has_fin || ov > max_v || (ov == max_v && oid < first_id))) {
            max_v = ov;
            first_id = oid;
            has_fin = 1;
        }
    }
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        s_max[wid] = max_v;
        s_id[wid] = first_id;
        s_fin[wid] = has_fin;
        s_bad[wid] = has_bad;
    }
    __syncthreads();
    if (wid == 0u) {
        max_v = (lane < 8u) ? s_max[lane] : -3.402823466e+38f;
        first_id = (lane < 8u) ? s_id[lane] : -1;
        has_fin = (lane < 8u) ? s_fin[lane] : 0;
        has_bad = (lane < 8u) ? s_bad[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(max_v, off, 32);
            const std::int32_t oid = __shfl_xor(first_id, off, 32);
            const std::int32_t ofin = __shfl_xor(has_fin, off, 32);
            has_bad |= __shfl_xor(has_bad, off, 32);
            if (ofin && (!has_fin || ov > max_v || (ov == max_v && oid < first_id))) {
                max_v = ov;
                first_id = oid;
                has_fin = 1;
            }
        }
        if (lane == 0u) {
            const std::size_t idx = static_cast<std::size_t>(row) * chunks + chunk;
            part_max[idx] = max_v;
            part_id[idx] = first_id;
            part_status[idx] = has_bad ? -1 : (has_fin ? 1 : 0);
        }
    }
}

__global__ void __launch_bounds__(64) mistral5_row_max_first_validate_f32_stage2_kernel(
    const float* __restrict__ part_max,
    const std::int32_t* __restrict__ part_id,
    const std::int32_t* __restrict__ part_status,
    RowMaxFirstStatus* __restrict__ out_rows,
    std::uint32_t chunks) {
    __shared__ float s_max[2];
    __shared__ std::int32_t s_id[2];
    __shared__ std::int32_t s_fin[2];
    __shared__ std::int32_t s_bad[2];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    float max_v = -3.402823466e+38f;
    std::int32_t first_id = -1;
    std::int32_t has_fin = 0;
    std::int32_t has_bad = 0;
    if (tid < chunks) {
        const std::size_t idx = static_cast<std::size_t>(row) * chunks + tid;
        const std::int32_t st = part_status[idx];
        if (st < 0) {
            has_bad = 1;
        } else if (st > 0) {
            max_v = part_max[idx];
            first_id = part_id[idx];
            has_fin = 1;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(max_v, off, 32);
        const std::int32_t oid = __shfl_xor(first_id, off, 32);
        const std::int32_t ofin = __shfl_xor(has_fin, off, 32);
        has_bad |= __shfl_xor(has_bad, off, 32);
        if (ofin && (!has_fin || ov > max_v || (ov == max_v && oid < first_id))) {
            max_v = ov;
            first_id = oid;
            has_fin = 1;
        }
    }
    if (lane == 0u) {
        s_max[wid] = max_v;
        s_id[wid] = first_id;
        s_fin[wid] = has_fin;
        s_bad[wid] = has_bad;
    }
    __syncthreads();
    if (tid == 0u) {
        max_v = s_max[0];
        first_id = s_id[0];
        has_fin = s_fin[0];
        has_bad = s_bad[0] | s_bad[1];
        if (s_fin[1] && (!has_fin || s_max[1] > max_v || (s_max[1] == max_v && s_id[1] < first_id))) {
            max_v = s_max[1];
            first_id = s_id[1];
            has_fin = 1;
        }
        out_rows[row] = RowMaxFirstStatus{
            max_v,
            has_bad ? -1 : (has_fin ? first_id : -1),
            has_bad ? -1 : (has_fin ? 1 : 0)};
    }
}

__global__ void __launch_bounds__(256) mistral5_top_p_collect_f32_stage1_kernel(
    const float* __restrict__ logits,
    TopPRowCollectOut* __restrict__ out_rows,
    double* __restrict__ part_z,
    double* __restrict__ part_cand_mass,
    std::uint32_t* __restrict__ part_fin,
    std::uint32_t* __restrict__ cand_counters,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    std::uint32_t chunks,
    TopPCollectBatchParams params) {
    __shared__ double s_z[8];
    __shared__ double s_cm[8];
    __shared__ std::uint32_t s_fin[8];

    const std::uint32_t chunk = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const std::uint32_t per = (local_vocab + chunks - 1u) / chunks;
    const std::uint32_t start = chunk * per;
    const std::uint32_t end = (start + per < local_vocab) ? (start + per) : local_vocab;
    const float* row_ptr = logits + static_cast<std::size_t>(row) * local_vocab;
    TopPCandidate* out_cands = out_rows[row].cands;

    const float lmax = params.lmax[row];
    const double inv_temp = 1.0 / static_cast<double>(params.temperature[row]);
    const float delta_cap = params.delta_cap[row];

    double z_acc = 0.0;
    double cm_acc = 0.0;
    std::uint32_t fin_acc = 0u;
    bool overflowed = false;

    for (std::uint32_t base = start + wid * 32u; base < end; base += 256u) {
        const std::uint32_t i = base + lane;
        const bool in_range = i < end;
        const float v = in_range ? row_ptr[i] : -__uint_as_float(0x7f800000u);
        const bool fin = in_range && isfinite(v);
        const double w = fin ? mistral5_sampling_weight_fast(v, lmax, inv_temp) : 0.0;
        z_acc += w;
        fin_acc += fin ? 1u : 0u;
        const bool is_cand = fin && ((v - lmax) >= delta_cap);
        if (is_cand) cm_acc += w;

        const std::uint32_t mask = static_cast<std::uint32_t>(__ballot(is_cand));
        if (mask != 0u && !overflowed) {
            const std::uint32_t wave_cnt = static_cast<std::uint32_t>(__popc(mask));
            const std::uint32_t lane_off =
                static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            std::uint32_t dst_base = kMistral5TopPCandCap;
            if (lane == 0u) {
                dst_base = atomicAdd(&cand_counters[row], wave_cnt);
            }
            dst_base = __shfl(dst_base, 0, 32);
            if (dst_base + wave_cnt > kMistral5TopPCandCap) {
                overflowed = true;
            }
            if (is_cand) {
                const std::uint32_t pos = dst_base + lane_off;
                if (pos < kMistral5TopPCandCap) {
                    out_cands[pos] = TopPCandidate{v, static_cast<std::int32_t>(vocab_offset + i)};
                }
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        z_acc += __shfl_xor(z_acc, off, 32);
        cm_acc += __shfl_xor(cm_acc, off, 32);
        fin_acc += __shfl_xor(fin_acc, off, 32);
    }
    if (lane == 0u) {
        s_z[wid] = z_acc;
        s_cm[wid] = cm_acc;
        s_fin[wid] = fin_acc;
    }
    __syncthreads();
    if (wid == 0u) {
        z_acc = (lane < 8u) ? s_z[lane] : 0.0;
        cm_acc = (lane < 8u) ? s_cm[lane] : 0.0;
        fin_acc = (lane < 8u) ? s_fin[lane] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            z_acc += __shfl_xor(z_acc, off, 32);
            cm_acc += __shfl_xor(cm_acc, off, 32);
            fin_acc += __shfl_xor(fin_acc, off, 32);
        }
        if (lane == 0u) {
            const std::size_t idx = static_cast<std::size_t>(row) * chunks + chunk;
            part_z[idx] = z_acc;
            part_cand_mass[idx] = cm_acc;
            part_fin[idx] = fin_acc;
        }
    }
}

__global__ void __launch_bounds__(64) mistral5_top_p_collect_f32_stage2_kernel(
    const double* __restrict__ part_z,
    const double* __restrict__ part_cand_mass,
    const std::uint32_t* __restrict__ part_fin,
    const std::uint32_t* __restrict__ cand_counters,
    TopPRowCollectOut* __restrict__ out_rows,
    std::uint32_t chunks) {
    __shared__ double s_z[2];
    __shared__ double s_cm[2];
    __shared__ std::uint32_t s_fin[2];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    double z_acc = 0.0;
    double cm_acc = 0.0;
    std::uint32_t fin_acc = 0u;
    if (tid < chunks) {
        const std::size_t idx = static_cast<std::size_t>(row) * chunks + tid;
        z_acc = part_z[idx];
        cm_acc = part_cand_mass[idx];
        fin_acc = part_fin[idx];
    }
    for (int off = 16; off > 0; off >>= 1) {
        z_acc += __shfl_xor(z_acc, off, 32);
        cm_acc += __shfl_xor(cm_acc, off, 32);
        fin_acc += __shfl_xor(fin_acc, off, 32);
    }
    if (lane == 0u) {
        s_z[wid] = z_acc;
        s_cm[wid] = cm_acc;
        s_fin[wid] = fin_acc;
    }
    __syncthreads();
    if (tid == 0u) {
        out_rows[row].summary = TopPCollectSummary{
            s_z[0] + s_z[1],
            s_cm[0] + s_cm[1],
            cand_counters[row],
            s_fin[0] + s_fin[1]};
    }
}

__global__ void __launch_bounds__(128) mistral5_top_p_radix_val_hist_f32_stage1_kernel(
    const float* __restrict__ logits,
    double* __restrict__ part_mass,
    std::uint32_t* __restrict__ part_cnt,
    std::uint32_t* __restrict__ part_min_key,
    std::uint32_t* __restrict__ part_max_key,
    std::uint32_t local_vocab,
    std::uint32_t chunks,
    TopPRadixValBatchParams params) {
    __shared__ double s_mass[16][128];
    __shared__ std::uint32_t s_cnt[16];
    __shared__ std::uint32_t s_min_key[16];
    __shared__ std::uint32_t s_max_key[16];

    const std::uint32_t chunk = blockIdx.x;
    const std::uint32_t arow = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t row = params.row_map[arow];

    for (std::uint32_t b = 0u; b < 16u; ++b) {
        s_mass[b][tid] = 0.0;
    }
    if (tid < 16u) {
        s_cnt[tid] = 0u;
        s_min_key[tid] = 0xffffffffu;
        s_max_key[tid] = 0u;
    }
    __syncthreads();

    const std::uint32_t per = (local_vocab + chunks - 1u) / chunks;
    const std::uint32_t start = chunk * per;
    const std::uint32_t end = (start + per < local_vocab) ? (start + per) : local_vocab;
    const float* row_ptr = logits + static_cast<std::size_t>(row) * local_vocab;

    const float lmax = params.lmax[arow];
    const double inv_temp = 1.0 / static_cast<double>(params.temperature[arow]);
    const std::uint32_t prefix = params.val_prefix[arow];
    const std::uint32_t pass = params.pass;
    const std::uint32_t shift = 28u - pass * 4u;
    const std::uint32_t mask = pass == 0u ? 0u : (0xffffffffu << (32u - pass * 4u));

    for (std::uint32_t i = start + tid; i < end; i += 128u) {
        const float v = row_ptr[i];
        if (!isfinite(v)) continue;
        const std::uint32_t key = mistral5_sampling_key(v);
        if ((key & mask) != prefix) continue;
        const std::uint32_t digit = (key >> shift) & 15u;
        s_mass[digit][tid] += mistral5_sampling_weight_exact(v, lmax, inv_temp);
        atomicAdd(&s_cnt[digit], 1u);
        atomicMin(&s_min_key[digit], key);
        atomicMax(&s_max_key[digit], key);
    }
    __syncthreads();

    const std::uint32_t b = tid >> 3u;
    const std::uint32_t sub = tid & 7u;
    double sum = 0.0;
    for (std::uint32_t k = 0u; k < 16u; ++k) {
        sum += s_mass[b][sub * 16u + k];
    }
    for (int off = 4; off > 0; off >>= 1) {
        sum += __shfl_xor(sum, off, 32);
    }
    if (sub == 0u) {
        const std::size_t idx = (static_cast<std::size_t>(arow) * chunks + chunk) * 16u + b;
        part_mass[idx] = sum;
        part_cnt[idx] = s_cnt[b];
        part_min_key[idx] = s_min_key[b];
        part_max_key[idx] = s_max_key[b];
    }
}

__global__ void __launch_bounds__(64) mistral5_top_p_radix_val_hist_f32_stage2_kernel(
    const double* __restrict__ part_mass,
    const std::uint32_t* __restrict__ part_cnt,
    const std::uint32_t* __restrict__ part_min_key,
    const std::uint32_t* __restrict__ part_max_key,
    TopPRadixValHist* __restrict__ out_hists,
    std::uint32_t chunks) {
    const std::uint32_t arow = blockIdx.x;
    const std::uint32_t b = threadIdx.x;
    if (b >= 16u) return;

    double mass = 0.0;
    std::uint32_t cnt = 0u;
    std::uint32_t min_k = 0xffffffffu;
    std::uint32_t max_k = 0u;
    const std::size_t row_base = static_cast<std::size_t>(arow) * chunks * 16u;
    for (std::uint32_t c = 0u; c < chunks; ++c) {
        const std::size_t idx = row_base + static_cast<std::size_t>(c) * 16u + b;
        const std::uint32_t cc = part_cnt[idx];
        if (cc > 0u) {
            mass += part_mass[idx];
            cnt += cc;
            const std::uint32_t ck_min = part_min_key[idx];
            const std::uint32_t ck_max = part_max_key[idx];
            if (ck_min < min_k) min_k = ck_min;
            if (ck_max > max_k) max_k = ck_max;
        }
    }
    out_hists[arow].mass[b] = mass;
    out_hists[arow].cnt[b] = cnt;
    out_hists[arow].min_key[b] = min_k;
    out_hists[arow].max_key[b] = max_k;
}

__global__ void __launch_bounds__(256) mistral5_top_p_radix_id_hist_f32_stage1_kernel(
    const float* __restrict__ logits,
    std::uint32_t* __restrict__ part_cnt,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    std::uint32_t chunks,
    TopPRadixIdBatchParams params) {
    __shared__ std::uint32_t s_cnt[256];

    const std::uint32_t chunk = blockIdx.x;
    const std::uint32_t arow = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t row = params.row_map[arow];

    s_cnt[tid] = 0u;
    __syncthreads();

    const std::uint32_t per = (local_vocab + chunks - 1u) / chunks;
    const std::uint32_t start = chunk * per;
    const std::uint32_t end = (start + per < local_vocab) ? (start + per) : local_vocab;
    const float* row_ptr = logits + static_cast<std::size_t>(row) * local_vocab;

    const std::uint32_t val_prefix = params.val_prefix[arow];
    const std::uint32_t id_prefix = params.id_prefix[arow];
    const std::uint32_t pass = params.pass;
    const std::uint32_t shift = 24u - pass * 8u;
    const std::uint32_t mask = pass == 0u ? 0u : (0xffffffffu << (32u - pass * 8u));

    for (std::uint32_t i = start + tid; i < end; i += 256u) {
        const float v = row_ptr[i];
        if (!isfinite(v) || mistral5_sampling_key(v) != val_prefix) continue;
        const std::uint32_t gi = vocab_offset + i;
        if ((gi & mask) != id_prefix) continue;
        atomicAdd(&s_cnt[(gi >> shift) & 255u], 1u);
    }
    __syncthreads();

    const std::size_t idx = (static_cast<std::size_t>(arow) * chunks + chunk) * 256u + tid;
    part_cnt[idx] = s_cnt[tid];
}

__global__ void __launch_bounds__(256) mistral5_top_p_radix_id_hist_f32_stage2_kernel(
    const std::uint32_t* __restrict__ part_cnt,
    std::uint32_t* __restrict__ out_counts_256,
    std::uint32_t chunks) {
    const std::uint32_t arow = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::size_t row_base = static_cast<std::size_t>(arow) * chunks * 256u;
    std::uint32_t acc = 0u;
    for (std::uint32_t c = 0u; c < chunks; ++c) {
        acc += part_cnt[row_base + static_cast<std::size_t>(c) * 256u + tid];
    }
    out_counts_256[static_cast<std::size_t>(arow) * 256u + tid] = acc;
}

__global__ void __launch_bounds__(256) mistral5_top_p_sample_cutoff_f32_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    std::int32_t* __restrict__ part_ids,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    std::uint32_t chunks,
    TopPCutoffSampleBatchParams params) {
    __shared__ float s_val[8];
    __shared__ std::int32_t s_id[8];

    const std::uint32_t chunk = blockIdx.x;
    const std::uint32_t arow = blockIdx.y;
    const std::uint32_t row = params.row_map[arow];
    const std::uint32_t per = (local_vocab + chunks - 1u) / chunks;
    const std::uint32_t start = chunk * per;
    const std::uint32_t end = (start + per < local_vocab) ? (start + per) : local_vocab;
    const float* row_ptr = logits + static_cast<std::size_t>(row) * local_vocab;

    const float lmax = params.lmax[arow];
    const std::int32_t first_id = params.first_id[arow];
    const std::uint32_t val_prefix = params.val_prefix[arow];
    const std::uint32_t id_prefix = params.id_prefix[arow];
    const float temp = params.temperature[arow];
    const float min_delta = params.min_delta[arow];
    const std::uint64_t seed = params.seed[arow];
    const std::uint64_t sidx = params.sample_index[arow];

    float best_v = -3.402823466e+38f;
    std::int32_t best_i = -1;

    for (std::uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        const float v = row_ptr[i];
        if (!isfinite(v)) continue;
        const std::uint32_t g_u = vocab_offset + i;
        const std::int32_t gi = static_cast<std::int32_t>(g_u);
        const std::uint32_t key = mistral5_sampling_key(v);
        const bool in_top_p = gi == first_id || key > val_prefix ||
            (key == val_prefix && g_u <= id_prefix);
        if (!in_top_p) continue;
        if (gi != first_id && (v - lmax) < min_delta) continue;
        const float u = ::shelf::kernel::sampling_uniform(
            seed, sidx, 0u, static_cast<std::uint64_t>(g_u));
        const float score = ((v - lmax) / temp) + ::shelf::kernel::sampling_gumbel(u);
        if (gumbel_cand_better(score, gi, best_v, best_i)) {
            best_v = score;
            best_i = gi;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const std::int32_t oi = __shfl_xor(best_i, off, 32);
        if (gumbel_cand_better(ov, oi, best_v, best_i)) {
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
        best_i = (lane < 8u) ? s_id[lane] : -1;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const std::int32_t oi = __shfl_xor(best_i, off, 32);
            if (gumbel_cand_better(ov, oi, best_v, best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            const std::size_t idx = static_cast<std::size_t>(arow) * chunks + chunk;
            part_vals[idx] = best_v;
            part_ids[idx] = best_i;
        }
    }
}

__global__ void __launch_bounds__(128) mistral5_top_p_sample_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    std::int32_t* __restrict__ out_ids,
    std::uint32_t vocab_size,
    TopPSamplingBatchParams params) {
    __shared__ double s_mass[16][128];
    __shared__ double s_bin_mass[16];
    __shared__ std::uint32_t s_bin_cnt[16];
    __shared__ std::uint32_t s_min_key[16];
    __shared__ std::uint32_t s_max_key[16];
    __shared__ std::uint32_t s_count[256];
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_id_prefix;
    __shared__ std::uint32_t s_needed;
    __shared__ std::uint32_t s_equal_count;
    __shared__ std::uint32_t s_done_val;
    __shared__ double s_remaining;
    __shared__ std::uint32_t s_bad;
    __shared__ float s_val[4];
    __shared__ std::int32_t s_id[4];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const float* row_ptr = logits + static_cast<std::size_t>(row) * vocab_size;
    const float lmax = params.lmax[row];
    const float temperature = params.temperature[row];
    const double inv_temp = 1.0 / static_cast<double>(temperature);
    const float top_p = params.top_p[row];
    const float min_p = params.min_p[row];
    const std::int32_t first_id = params.first_id[row];

    if (tid == 0u) {
        out_vals[row] = -3.402823466e+38f;
        out_ids[row] = -1;
        s_prefix = 0u;
        s_id_prefix = 0u;
        s_needed = 0u;
        s_equal_count = 0u;
        s_done_val = 0u;
        s_remaining = 0.0;
        s_bad = 0u;
    }
    __syncthreads();

    for (std::uint32_t pass = 0u; pass < 8u; ++pass) {
        if (s_done_val != 0u) break;
        const std::uint32_t shift = 28u - pass * 4u;
        const std::uint32_t mask = pass == 0u ? 0u : (0xffffffffu << (32u - pass * 4u));
        for (std::uint32_t b = 0u; b < 16u; ++b) s_mass[b][tid] = 0.0;
        if (tid < 16u) {
            s_bin_cnt[tid] = 0u;
            s_min_key[tid] = 0xffffffffu;
            s_max_key[tid] = 0u;
        }
        __syncthreads();

        for (std::uint32_t v = tid; v < vocab_size; v += 128u) {
            const float value = row_ptr[v];
            if (!isfinite(value)) continue;
            const std::uint32_t key = mistral5_sampling_key(value);
            if ((key & mask) != s_prefix) continue;
            const std::uint32_t digit = (key >> shift) & 15u;
            s_mass[digit][tid] += mistral5_sampling_weight_exact(value, lmax, inv_temp);
            atomicAdd(&s_bin_cnt[digit], 1u);
            atomicMin(&s_min_key[digit], key);
            atomicMax(&s_max_key[digit], key);
        }
        __syncthreads();

        const std::uint32_t b = tid >> 3u;
        const std::uint32_t sub = tid & 7u;
        double sum = 0.0;
        for (std::uint32_t k = 0u; k < 16u; ++k) sum += s_mass[b][sub * 16u + k];
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
        if (sub == 0u) s_bin_mass[b] = sum;
        __syncthreads();

        if (tid == 0u) {
            if (pass == 0u) {
                double z = 0.0;
                for (std::uint32_t d = 0u; d < 16u; ++d) z += s_bin_mass[d];
                s_remaining = static_cast<double>(top_p) * z;
            }
            double acc = 0.0;
            double before = 0.0;
            int selected = -1;
            for (int d = 15; d >= 0; --d) {
                const double mass = s_bin_mass[d];
                if (!(mass > 0.0)) continue;
                selected = d;
                before = acc;
                acc += mass;
                if (acc >= s_remaining) break;
            }
            if (selected < 0) {
                s_bad = 1u;
            } else {
                s_remaining -= before;
                if (s_min_key[selected] == s_max_key[selected]) {
                    s_prefix = s_min_key[selected];
                    s_equal_count = s_bin_cnt[selected];
                    s_done_val = 1u;
                } else {
                    s_prefix |= static_cast<std::uint32_t>(selected) << shift;
                    if (pass == 7u) {
                        s_equal_count = s_bin_cnt[selected];
                        s_done_val = 1u;
                    }
                }
            }
        }
        __syncthreads();
        if (s_bad) return;
    }

    if (tid == 0u) {
        const std::uint32_t equal_count = s_equal_count;
        const float cutoff = mistral5_sampling_key_value(s_prefix);
        const double weight = mistral5_sampling_weight(cutoff, lmax, temperature);
        std::uint32_t needed = 1u;
        if (equal_count == 0u) {
            s_bad = 1u;
        } else if (s_remaining > 0.0 && weight > 0.0) {
            const double raw = ceil(s_remaining / weight);
            needed = raw <= 1.0 ? 1u : (raw >= static_cast<double>(equal_count)
                ? equal_count : static_cast<std::uint32_t>(raw));
        } else if (s_remaining > 0.0) {
            needed = equal_count;
        }
        s_needed = needed;
        s_id_prefix = needed >= equal_count ? (vocab_size - 1u) : 0u;
    }
    __syncthreads();
    if (s_bad) return;

    if (s_needed < s_equal_count) {
        for (std::uint32_t pass = 0u; pass < 4u; ++pass) {
            const std::uint32_t shift = 24u - pass * 8u;
            if (((vocab_size - 1u) >> shift) == 0u) continue;
            const std::uint32_t mask = pass == 0u ? 0u : (0xffffffffu << (32u - pass * 8u));
            s_count[tid] = 0u;
            s_count[tid + 128u] = 0u;
            __syncthreads();
            for (std::uint32_t v = tid; v < vocab_size; v += 128u) {
                const float value = row_ptr[v];
                if (!isfinite(value) || mistral5_sampling_key(value) != s_prefix) continue;
                if ((v & mask) != s_id_prefix) continue;
                const std::uint32_t digit = (v >> shift) & 255u;
                atomicAdd(&s_count[digit], 1u);
            }
            __syncthreads();
            if (tid == 0u) {
                std::uint32_t acc = 0u;
                int selected = -1;
                for (std::uint32_t d = 0u; d < 256u; ++d) {
                    if (s_count[d] == 0u) continue;
                    if (acc + s_count[d] >= s_needed) {
                        selected = static_cast<int>(d);
                        break;
                    }
                    acc += s_count[d];
                }
                if (selected < 0) {
                    s_bad = 1u;
                } else {
                    s_id_prefix |= static_cast<std::uint32_t>(selected) << shift;
                    s_needed -= acc;
                }
            }
            __syncthreads();
            if (s_bad) return;
        }
    }

    float best_v = -3.402823466e+38f;
    std::int32_t best_i = -1;
    for (std::uint32_t v = tid; v < vocab_size; v += 128u) {
        const float value = row_ptr[v];
        if (!isfinite(value)) continue;
        const std::uint32_t key = mistral5_sampling_key(value);
        const bool in_top_p = static_cast<std::int32_t>(v) == first_id ||
            key > s_prefix || (key == s_prefix && v <= s_id_prefix);
        if (!in_top_p) continue;
        const double weight = mistral5_sampling_weight(value, lmax, temperature);
        if (static_cast<std::int32_t>(v) != first_id && min_p > 0.0f &&
            static_cast<float>(weight) < min_p) continue;
        const float u = ::shelf::kernel::sampling_uniform(
            params.seed[row], params.sample_index[row], 0u, static_cast<std::uint64_t>(v));
        const float score = ((value - lmax) / temperature) +
            ::shelf::kernel::sampling_gumbel(u);
        if (gumbel_cand_better(score, static_cast<std::int32_t>(v), best_v, best_i)) {
            best_v = score;
            best_i = static_cast<std::int32_t>(v);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const std::int32_t oi = __shfl_xor(best_i, off, 32);
        if (gumbel_cand_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    if (lane == 0u) {
        s_val[wid] = best_v;
        s_id[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0u) {
        best_v = lane < 4u ? s_val[lane] : -3.402823466e+38f;
        best_i = lane < 4u ? s_id[lane] : -1;
        for (int off = 2; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const std::int32_t oi = __shfl_xor(best_i, off, 32);
            if (gumbel_cand_better(ov, oi, best_v, best_i)) {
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

__device__ __forceinline__ float fp16_bits_to_f32_ops(std::uint16_t bits) {
    fp16_t h{};
    *reinterpret_cast<std::uint16_t*>(&h) = bits;
    return static_cast<float>(h.value);
}

__device__ __forceinline__ float wave32_max_ops(float x) {
    x = fmaxf(x, __shfl_xor(x, 16, 32));
    x = fmaxf(x, __shfl_xor(x, 8, 32));
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    return x;
}

__device__ __forceinline__ std::int32_t ops_sudot4(
    std::int32_t a, std::int32_t b, std::int32_t c) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ float exl3_activation_scale(float peak) {
    const float scale = peak / 127.0f;
    const std::uint32_t bits = __float_as_uint(scale);
    return bits >= 0x00800000u && bits < 0x7f800000u ? scale : 0.0f;
}

struct Exl3GroupDesc {
    const std::uint32_t* trellis[4];
    const std::uint16_t* suh[4];
    const std::uint16_t* svh[4];
    bf16_t* out[4];
    std::uint32_t nb_end[4];
    std::uint32_t item_splits[4];
    std::uint32_t n_cols[4];
    std::uint32_t rate_x2[4];
    std::uint32_t num_items;
};

template <std::uint32_t kRows, bool kFastRate12, bool kApplySqRelu>
__global__ void __launch_bounds__(256) mistral5_exl3_nmajor_fused_decode_kernel(
    Exl3GroupDesc desc,
    const bf16_t* __restrict__ input,
    std::uint32_t k,
    float clamp_scale,
    float inv_clamp_scale) {
    constexpr float kInvSqrt128 = 0.08838834764831844055f;
    extern __shared__ __align__(16) std::uint8_t smem[];
    const std::uint32_t groups = k >> 7u;
    std::int8_t* s_codes = reinterpret_cast<std::int8_t*>(smem);
    float* s_scales = reinterpret_cast<float*>(smem + static_cast<std::size_t>(kRows) * k);
    float* s_y = s_scales + static_cast<std::size_t>(kRows) * groups;

    const std::uint32_t g_nb = blockIdx.x;
    std::uint32_t item = 0u;
    while (item + 1u < desc.num_items && g_nb >= desc.nb_end[item]) ++item;
    const std::uint32_t nb_base = item == 0u ? 0u : desc.nb_end[item - 1u];
    const std::uint32_t nb = g_nb - nb_base;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t col = lane & 15u;
    const std::uint32_t half = lane >> 4u;

    const std::uint16_t* suh = desc.suh[item];
    const std::uint16_t* svh = desc.svh[item];
    const std::uint32_t* trellis = desc.trellis[item];
    bf16_t* out_base = desc.out[item];
    const std::uint32_t out_cols = desc.n_cols[item];

    #pragma unroll
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        const bf16_t* x_row = input + static_cast<std::size_t>(r) * k;
        std::int8_t* c_dst = s_codes + static_cast<std::size_t>(r) * k;
        float* s_dst = s_scales + static_cast<std::size_t>(r) * groups;
        for (std::uint32_t g = wave; g < groups; g += 8u) {
            const std::uint32_t c = g * 128u + lane * 4u;
            const uint2 raw = *reinterpret_cast<const uint2*>(x_row + c);
            const uint2 hs = *reinterpret_cast<const uint2*>(suh + c);
            float v0 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(raw.x & 0xffffu)}) *
                       fp16_bits_to_f32_ops(static_cast<std::uint16_t>(hs.x & 0xffffu));
            float v1 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(raw.x >> 16u)}) *
                       fp16_bits_to_f32_ops(static_cast<std::uint16_t>(hs.x >> 16u));
            float v2 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(raw.y & 0xffffu)}) *
                       fp16_bits_to_f32_ops(static_cast<std::uint16_t>(hs.y & 0xffffu));
            float v3 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(raw.y >> 16u)}) *
                       fp16_bits_to_f32_ops(static_cast<std::uint16_t>(hs.y >> 16u));
            ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            peak = wave32_max_ops(peak);
            const float sc = exl3_activation_scale(peak);
            std::uint32_t packed = 0u;
            if (sc > 0.0f) {
                const std::int8_t q0 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v0 / sc), -128.0f), 127.0f)));
                const std::int8_t q1 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v1 / sc), -128.0f), 127.0f)));
                const std::int8_t q2 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v2 / sc), -128.0f), 127.0f)));
                const std::int8_t q3 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v3 / sc), -128.0f), 127.0f)));
                packed = (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q0))) |
                         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q1)) << 8u) |
                         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q2)) << 16u) |
                         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q3)) << 24u);
            }
            *reinterpret_cast<std::uint32_t*>(c_dst + c) = packed;
            if (lane == 0u) s_dst[g] = sc;
        }
    }
    __syncthreads();

    const std::uint32_t nt = nb * 8u + wave;
    float accf[kRows];
    #pragma unroll
    for (std::uint32_t r = 0u; r < kRows; ++r) accf[r] = 0.0f;

    if constexpr (kFastRate12) {
        using namespace ::shelf::kernel::exl3_detail::mul24;
        constexpr std::uint32_t kWords = 48u;
        constexpr std::uint32_t kGroupWords = 384u;
        const std::uint32_t* wp =
            trellis + static_cast<std::size_t>(nt) * (k >> 4u) * kWords + lane;
        for (std::uint32_t g = 0u; g < groups; ++g) {
            std::uint32_t cf[12];
            #pragma unroll
            for (std::uint32_t wi = 0u; wi < 12u; ++wi) {
                cf[wi] = __builtin_nontemporal_load(wp + wi * 32u);
            }
            wp += kGroupWords;

            std::int32_t acc[kRows];
            #pragma unroll
            for (std::uint32_t r = 0u; r < kRows; ++r) acc[r] = 0;

            auto dot_tile = [&](std::uint32_t s, fast_i32x2_t b) {
                const std::uint32_t x_off = g * 128u + s * 16u + half * 8u;
                #pragma unroll
                for (std::uint32_t r = 0u; r < kRows; ++r) {
                    const std::int8_t* xp = s_codes + static_cast<std::size_t>(r) * k + x_off;
                    const std::int32_t x0 = *reinterpret_cast<const std::int32_t*>(xp);
                    const std::int32_t x1 = *reinterpret_cast<const std::int32_t*>(xp + 4u);
                    acc[r] = ops_sudot4(x0, b[0], acc[r]);
                    acc[r] = ops_sudot4(x1, b[1], acc[r]);
                }
            };

            dot_tile(0u, fast_decode_tile_rate12<false, true>(cf[0], cf[1], lane));
            dot_tile(1u, fast_decode_tile_rate12<true, true>(cf[1], cf[2], lane));
            dot_tile(2u, fast_decode_tile_rate12<false, true>(cf[3], cf[4], lane));
            dot_tile(3u, fast_decode_tile_rate12<true, true>(cf[4], cf[5], lane));
            dot_tile(4u, fast_decode_tile_rate12<false, true>(cf[6], cf[7], lane));
            dot_tile(5u, fast_decode_tile_rate12<true, true>(cf[7], cf[8], lane));
            dot_tile(6u, fast_decode_tile_rate12<false, true>(cf[9], cf[10], lane));
            dot_tile(7u, fast_decode_tile_rate12<true, true>(cf[10], cf[11], lane));

            #pragma unroll
            for (std::uint32_t r = 0u; r < kRows; ++r) {
                accf[r] += static_cast<float>(acc[r]) * s_scales[static_cast<std::size_t>(r) * groups + g];
            }
        }
    } else {
        using namespace ::shelf::kernel::exl3_detail::mul24;
        const std::uint32_t rate_x2 = desc.rate_x2[item];
        const std::uint32_t kWords = 4u * rate_x2;
        const std::uint32_t kBits = 128u * rate_x2;
        const std::uint32_t base_bit = (lane * 4u * rate_x2 + (rate_x2 >> 1u) + kBits - 16u) % kBits;
        const std::uint32_t off = base_bit & 31u;
        const std::uint32_t i0 = base_bit >> 5u;
        const std::uint32_t i1 = (i0 + 1u) % kWords;
        const std::uint32_t i2 = (i0 + 2u) % kWords;
        const std::uint32_t* tile_base = trellis + static_cast<std::size_t>(nt) * (k >> 4u) * kWords;

        for (std::uint32_t g = 0u; g < groups; ++g) {
            std::int32_t acc[kRows];
            #pragma unroll
            for (std::uint32_t r = 0u; r < kRows; ++r) acc[r] = 0;
            for (std::uint32_t s = 0u; s < 8u; ++s) {
                const std::uint32_t* tile = tile_base + static_cast<std::size_t>(g * 8u + s) * kWords;
                const std::uint32_t w0 = tile[i0];
                const std::uint32_t w1 = tile[i1];
                const std::uint32_t w2 = load_w2_dynamic(tile, i2, off, rate_x2);
                const std::uint64_t u01 = prepare_dynamic_u01(w0, w1, w2, off);
                std::uint32_t p0 = 0u;
                std::uint32_t p1 = 0u;
                #pragma unroll
                for (std::uint32_t i = 0u; i < 4u; ++i) {
                    const std::uint32_t st = trellis_state_dynamic64(u01, w2, off, rate_x2, i);
                    const std::uint32_t b3 = __builtin_amdgcn_udot4(__umul24(st, 0xDCD12Du), 0x01010101u, 3u, false);
                    p0 |= (b3 >> 2u) << (i * 8u);
                }
                #pragma unroll
                for (std::uint32_t i = 0u; i < 4u; ++i) {
                    const std::uint32_t st = trellis_state_dynamic64(u01, w2, off, rate_x2, i + 4u);
                    const std::uint32_t b3 = __builtin_amdgcn_udot4(__umul24(st, 0xDCD12Du), 0x01010101u, 3u, false);
                    p1 |= (b3 >> 2u) << (i * 8u);
                }
                const std::int32_t b0 = static_cast<std::int32_t>(p0 ^ 0x80808080u);
                const std::int32_t b1 = static_cast<std::int32_t>(p1 ^ 0x80808080u);
                const std::uint32_t x_off = g * 128u + s * 16u + half * 8u;
                #pragma unroll
                for (std::uint32_t r = 0u; r < kRows; ++r) {
                    const std::int8_t* xp = s_codes + static_cast<std::size_t>(r) * k + x_off;
                    const std::int32_t x0 = *reinterpret_cast<const std::int32_t*>(xp);
                    const std::int32_t x1 = *reinterpret_cast<const std::int32_t*>(xp + 4u);
                    acc[r] = ops_sudot4(x0, b0, acc[r]);
                    acc[r] = ops_sudot4(x1, b1, acc[r]);
                }
            }
            #pragma unroll
            for (std::uint32_t r = 0u; r < kRows; ++r) {
                accf[r] += static_cast<float>(acc[r]) * s_scales[static_cast<std::size_t>(r) * groups + g];
            }
        }
    }

    #pragma unroll
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        accf[r] += __shfl_xor(accf[r], 16, 32);
        if (half == 0u) {
            s_y[r * 128u + wave * 16u + col] = accf[r] * ::shelf::quantization::exl3::kExl3Int8GridStep;
        }
    }
    __syncthreads();

    if (wave < kRows) {
        const std::uint32_t r = wave;
        const std::uint32_t d = lane * 4u;
        const std::uint32_t n_off = nb * 128u + d;
        float v0 = s_y[r * 128u + d + 0u];
        float v1 = s_y[r * 128u + d + 1u];
        float v2 = s_y[r * 128u + d + 2u];
        float v3 = s_y[r * 128u + d + 3u];
        ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
        const uint2 sv = *reinterpret_cast<const uint2*>(svh + n_off);
        auto ep = [&](float v, std::uint16_t sv_bits) -> bf16_t {
            const bf16_t bf = f32_to_bf16_dev(v * kInvSqrt128 * fp16_bits_to_f32_ops(sv_bits));
            if constexpr (!kApplySqRelu) {
                return bf;
            } else {
                const float x = bf16_to_f32_dev(bf);
                if (!(x > 0.0f)) return bf16_t{0u};
                const float c = clamp_scale * tanhf(x * inv_clamp_scale);
                return f32_to_bf16_dev(c * c);
            }
        };
        bf16_t* dst = out_base + static_cast<std::size_t>(r) * out_cols + n_off;
        dst[0] = ep(v0, static_cast<std::uint16_t>(sv.x & 0xffffu));
        dst[1] = ep(v1, static_cast<std::uint16_t>(sv.x >> 16u));
        dst[2] = ep(v2, static_cast<std::uint16_t>(sv.y & 0xffffu));
        dst[3] = ep(v3, static_cast<std::uint16_t>(sv.y >> 16u));
    }
}
template <std::uint32_t kRows, bool kFastRate12, bool kApplySqRelu>
__global__ void __launch_bounds__(256) mistral5_exl3_nmajor_fused_decode_splitk_kernel(
    Exl3GroupDesc desc,
    const bf16_t* __restrict__ input,
    std::uint32_t k,
    std::uint32_t split_k,
    std::uint32_t max_split_groups,
    float* __restrict__ splitk_yprime,
    std::uint32_t* __restrict__ splitk_ctl,
    float clamp_scale,
    float inv_clamp_scale) {
    constexpr float kInvSqrt128 = 0.08838834764831844055f;
    extern __shared__ __align__(16) std::uint8_t smem[];
    __shared__ std::uint32_t s_is_last;

    const std::uint32_t groups = k >> 7u;
    const std::uint32_t g_nb = blockIdx.x;
    const std::uint32_t sp = blockIdx.y;
    const std::uint32_t g_begin = (groups * sp) / split_k;
    const std::uint32_t g_end = (groups * (sp + 1u)) / split_k;
    const std::uint32_t my_groups = g_end - g_begin;
    const std::uint32_t local_k = max_split_groups << 7u;

    std::int8_t* s_codes = reinterpret_cast<std::int8_t*>(smem);
    float* s_scales = reinterpret_cast<float*>(smem + static_cast<std::size_t>(kRows) * local_k);

    std::uint32_t item = 0u;
    while (item + 1u < desc.num_items && g_nb >= desc.nb_end[item]) ++item;
    const std::uint32_t nb_base = item == 0u ? 0u : desc.nb_end[item - 1u];
    const std::uint32_t nb = g_nb - nb_base;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t col = lane & 15u;
    const std::uint32_t half = lane >> 4u;

    const std::uint16_t* suh = desc.suh[item];
    const std::uint16_t* svh = desc.svh[item];
    const std::uint32_t* trellis = desc.trellis[item];
    bf16_t* out_base = desc.out[item];
    const std::uint32_t out_cols = desc.n_cols[item];

    #pragma unroll
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        const bf16_t* x_row = input + static_cast<std::size_t>(r) * k;
        std::int8_t* c_dst = s_codes + static_cast<std::size_t>(r) * local_k;
        float* s_dst = s_scales + static_cast<std::size_t>(r) * max_split_groups;
        for (std::uint32_t lg = wave; lg < my_groups; lg += 8u) {
            const std::uint32_t g = g_begin + lg;
            const std::uint32_t c_global = g * 128u + lane * 4u;
            const std::uint32_t c_local = lg * 128u + lane * 4u;
            const uint2 raw = *reinterpret_cast<const uint2*>(x_row + c_global);
            const uint2 hs = *reinterpret_cast<const uint2*>(suh + c_global);
            float v0 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(raw.x & 0xffffu)}) *
                       fp16_bits_to_f32_ops(static_cast<std::uint16_t>(hs.x & 0xffffu));
            float v1 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(raw.x >> 16u)}) *
                       fp16_bits_to_f32_ops(static_cast<std::uint16_t>(hs.x >> 16u));
            float v2 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(raw.y & 0xffffu)}) *
                       fp16_bits_to_f32_ops(static_cast<std::uint16_t>(hs.y & 0xffffu));
            float v3 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(raw.y >> 16u)}) *
                       fp16_bits_to_f32_ops(static_cast<std::uint16_t>(hs.y >> 16u));
            ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            peak = wave32_max_ops(peak);
            const float sc = exl3_activation_scale(peak);
            std::uint32_t packed = 0u;
            if (sc > 0.0f) {
                const std::int8_t q0 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v0 / sc), -128.0f), 127.0f)));
                const std::int8_t q1 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v1 / sc), -128.0f), 127.0f)));
                const std::int8_t q2 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v2 / sc), -128.0f), 127.0f)));
                const std::int8_t q3 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v3 / sc), -128.0f), 127.0f)));
                packed = (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q0))) |
                         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q1)) << 8u) |
                         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q2)) << 16u) |
                         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q3)) << 24u);
            }
            *reinterpret_cast<std::uint32_t*>(c_dst + c_local) = packed;
            if (lane == 0u) s_dst[lg] = sc;
        }
    }
    __syncthreads();

    const std::uint32_t nt = nb * 8u + wave;
    float accf[kRows];
    #pragma unroll
    for (std::uint32_t r = 0u; r < kRows; ++r) accf[r] = 0.0f;

    if constexpr (kFastRate12) {
        using namespace ::shelf::kernel::exl3_detail::mul24;
        constexpr std::uint32_t kWords = 48u;
        constexpr std::uint32_t kGroupWords = 384u;
        const std::uint32_t* wp =
            trellis + (static_cast<std::size_t>(nt) * (k >> 4u) + static_cast<std::size_t>(g_begin) * 8u) * kWords + lane;
        for (std::uint32_t lg = 0u; lg < my_groups; ++lg) {
            std::uint32_t cf[12];
            #pragma unroll
            for (std::uint32_t wi = 0u; wi < 12u; ++wi) {
                cf[wi] = __builtin_nontemporal_load(wp + wi * 32u);
            }
            wp += kGroupWords;

            std::int32_t acc[kRows];
            #pragma unroll
            for (std::uint32_t r = 0u; r < kRows; ++r) acc[r] = 0;

            auto dot_tile = [&](std::uint32_t s, fast_i32x2_t b) {
                const std::uint32_t x_off = lg * 128u + s * 16u + half * 8u;
                #pragma unroll
                for (std::uint32_t r = 0u; r < kRows; ++r) {
                    const std::int8_t* xp = s_codes + static_cast<std::size_t>(r) * local_k + x_off;
                    const std::int32_t x0 = *reinterpret_cast<const std::int32_t*>(xp);
                    const std::int32_t x1 = *reinterpret_cast<const std::int32_t*>(xp + 4u);
                    acc[r] = ops_sudot4(x0, b[0], acc[r]);
                    acc[r] = ops_sudot4(x1, b[1], acc[r]);
                }
            };

            dot_tile(0u, fast_decode_tile_rate12<false, true>(cf[0], cf[1], lane));
            dot_tile(1u, fast_decode_tile_rate12<true, true>(cf[1], cf[2], lane));
            dot_tile(2u, fast_decode_tile_rate12<false, true>(cf[3], cf[4], lane));
            dot_tile(3u, fast_decode_tile_rate12<true, true>(cf[4], cf[5], lane));
            dot_tile(4u, fast_decode_tile_rate12<false, true>(cf[6], cf[7], lane));
            dot_tile(5u, fast_decode_tile_rate12<true, true>(cf[7], cf[8], lane));
            dot_tile(6u, fast_decode_tile_rate12<false, true>(cf[9], cf[10], lane));
            dot_tile(7u, fast_decode_tile_rate12<true, true>(cf[10], cf[11], lane));

            #pragma unroll
            for (std::uint32_t r = 0u; r < kRows; ++r) {
                accf[r] += static_cast<float>(acc[r]) * s_scales[static_cast<std::size_t>(r) * max_split_groups + lg];
            }
        }
    } else {
        using namespace ::shelf::kernel::exl3_detail::mul24;
        const std::uint32_t rate_x2 = desc.rate_x2[item];
        const std::uint32_t kWords = 4u * rate_x2;
        const std::uint32_t kBits = 128u * rate_x2;
        const std::uint32_t base_bit = (lane * 4u * rate_x2 + (rate_x2 >> 1u) + kBits - 16u) % kBits;
        const std::uint32_t off = base_bit & 31u;
        const std::uint32_t i0 = base_bit >> 5u;
        const std::uint32_t i1 = (i0 + 1u) % kWords;
        const std::uint32_t i2 = (i0 + 2u) % kWords;
        const std::uint32_t* tile_base = trellis + static_cast<std::size_t>(nt) * (k >> 4u) * kWords;

        for (std::uint32_t lg = 0u; lg < my_groups; ++lg) {
            const std::uint32_t g = g_begin + lg;
            std::int32_t acc[kRows];
            #pragma unroll
            for (std::uint32_t r = 0u; r < kRows; ++r) acc[r] = 0;
            for (std::uint32_t s = 0u; s < 8u; ++s) {
                const std::uint32_t* tile = tile_base + static_cast<std::size_t>(g * 8u + s) * kWords;
                const std::uint32_t w0 = tile[i0];
                const std::uint32_t w1 = tile[i1];
                const std::uint32_t w2 = load_w2_dynamic(tile, i2, off, rate_x2);
                const std::uint64_t u01 = prepare_dynamic_u01(w0, w1, w2, off);
                std::uint32_t p0 = 0u;
                std::uint32_t p1 = 0u;
                #pragma unroll
                for (std::uint32_t i = 0u; i < 4u; ++i) {
                    const std::uint32_t st = trellis_state_dynamic64(u01, w2, off, rate_x2, i);
                    const std::uint32_t b3 = __builtin_amdgcn_udot4(__umul24(st, 0xDCD12Du), 0x01010101u, 3u, false);
                    p0 |= (b3 >> 2u) << (i * 8u);
                }
                #pragma unroll
                for (std::uint32_t i = 0u; i < 4u; ++i) {
                    const std::uint32_t st = trellis_state_dynamic64(u01, w2, off, rate_x2, i + 4u);
                    const std::uint32_t b3 = __builtin_amdgcn_udot4(__umul24(st, 0xDCD12Du), 0x01010101u, 3u, false);
                    p1 |= (b3 >> 2u) << (i * 8u);
                }
                const std::int32_t b0 = static_cast<std::int32_t>(p0 ^ 0x80808080u);
                const std::int32_t b1 = static_cast<std::int32_t>(p1 ^ 0x80808080u);
                const std::uint32_t x_off = lg * 128u + s * 16u + half * 8u;
                #pragma unroll
                for (std::uint32_t r = 0u; r < kRows; ++r) {
                    const std::int8_t* xp = s_codes + static_cast<std::size_t>(r) * local_k + x_off;
                    const std::int32_t x0 = *reinterpret_cast<const std::int32_t*>(xp);
                    const std::int32_t x1 = *reinterpret_cast<const std::int32_t*>(xp + 4u);
                    acc[r] = ops_sudot4(x0, b0, acc[r]);
                    acc[r] = ops_sudot4(x1, b1, acc[r]);
                }
            }
            #pragma unroll
            for (std::uint32_t r = 0u; r < kRows; ++r) {
                accf[r] += static_cast<float>(acc[r]) * s_scales[static_cast<std::size_t>(r) * max_split_groups + lg];
            }
        }
    }

    float* part_base = splitk_yprime +
        (static_cast<std::size_t>(g_nb) * split_k + sp) * (static_cast<std::size_t>(kRows) * 128u);
    #pragma unroll
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        accf[r] += __shfl_xor(accf[r], 16, 32);
        if (half == 0u) {
            part_base[r * 128u + wave * 16u + col] = accf[r] * ::shelf::quantization::exl3::kExl3Int8GridStep;
        }
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (tid == 0u) {
        const std::uint32_t done = __hip_atomic_fetch_add(
            splitk_ctl + g_nb, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_is_last = (done == split_k - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (tid == 0u) {
        __hip_atomic_store(splitk_ctl + g_nb, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    if (wave < kRows) {
        const std::uint32_t r = wave;
        const std::uint32_t d = lane * 4u;
        const std::uint32_t n_off = nb * 128u + d;
        float v0 = 0.0f;
        float v1 = 0.0f;
        float v2 = 0.0f;
        float v3 = 0.0f;
        for (std::uint32_t ksp = 0u; ksp < split_k; ++ksp) {
            const float* p = splitk_yprime +
                (static_cast<std::size_t>(g_nb) * split_k + ksp) * (static_cast<std::size_t>(kRows) * 128u) +
                r * 128u + d;
            const float4 fv = *reinterpret_cast<const float4*>(p);
            v0 += fv.x;
            v1 += fv.y;
            v2 += fv.z;
            v3 += fv.w;
        }
        ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
        const uint2 sv = *reinterpret_cast<const uint2*>(svh + n_off);
        auto ep = [&](float v, std::uint16_t sv_bits) -> bf16_t {
            const bf16_t bf = f32_to_bf16_dev(v * kInvSqrt128 * fp16_bits_to_f32_ops(sv_bits));
            if constexpr (!kApplySqRelu) {
                return bf;
            } else {
                const float x = bf16_to_f32_dev(bf);
                if (!(x > 0.0f)) return bf16_t{0u};
                const float c = clamp_scale * tanhf(x * inv_clamp_scale);
                return f32_to_bf16_dev(c * c);
            }
        };
        bf16_t* dst = out_base + static_cast<std::size_t>(r) * out_cols + n_off;
        dst[0] = ep(v0, static_cast<std::uint16_t>(sv.x & 0xffffu));
        dst[1] = ep(v1, static_cast<std::uint16_t>(sv.x >> 16u));
        dst[2] = ep(v2, static_cast<std::uint16_t>(sv.y & 0xffffu));
        dst[3] = ep(v3, static_cast<std::uint16_t>(sv.y >> 16u));
    }
}

__global__ void __launch_bounds__(256) mistral5_exl3_group_rotate_quantize_kernel(
    Exl3GroupDesc desc,
    const bf16_t* __restrict__ input,
    std::int8_t* __restrict__ act_codes,
    float* __restrict__ act_scales,
    std::uint32_t rows,
    std::uint32_t k) {
    constexpr float kInvSqrt128 = 0.08838834764831844055f;
    const std::uint32_t r = blockIdx.x;
    const std::uint32_t item = blockIdx.y;
    if (r >= rows || item >= desc.num_items) return;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t groups = k >> 7u;
    const bf16_t* x_row = input + static_cast<std::size_t>(r) * k;
    const std::uint16_t* suh = desc.suh[item];
    const std::size_t out_row = static_cast<std::size_t>(item) * rows + r;
    std::int8_t* c_dst = act_codes + out_row * k;
    float* s_dst = act_scales + out_row * groups;

    for (std::uint32_t g = wave; g < groups; g += 8u) {
        const std::uint32_t c = g * 128u + lane * 4u;
        const uint2 raw = *reinterpret_cast<const uint2*>(x_row + c);
        const uint2 hs = *reinterpret_cast<const uint2*>(suh + c);
        float v0 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(raw.x & 0xffffu)}) *
                   fp16_bits_to_f32_ops(static_cast<std::uint16_t>(hs.x & 0xffffu));
        float v1 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(raw.x >> 16u)}) *
                   fp16_bits_to_f32_ops(static_cast<std::uint16_t>(hs.x >> 16u));
        float v2 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(raw.y & 0xffffu)}) *
                   fp16_bits_to_f32_ops(static_cast<std::uint16_t>(hs.y & 0xffffu));
        float v3 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(raw.y >> 16u)}) *
                   fp16_bits_to_f32_ops(static_cast<std::uint16_t>(hs.y >> 16u));
        ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        peak = wave32_max_ops(peak);
        const float sc = exl3_activation_scale(peak);
        std::uint32_t packed = 0u;
        if (sc > 0.0f) {
            const std::int8_t q0 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v0 / sc), -128.0f), 127.0f)));
            const std::int8_t q1 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v1 / sc), -128.0f), 127.0f)));
            const std::int8_t q2 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v2 / sc), -128.0f), 127.0f)));
            const std::int8_t q3 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v3 / sc), -128.0f), 127.0f)));
            packed = (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q0))) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q1)) << 8u) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q2)) << 16u) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q3)) << 24u);
        }
        *reinterpret_cast<std::uint32_t*>(c_dst + c) = packed;
        if (lane == 0u) s_dst[g] = sc;
    }
}

template <std::uint32_t kMTiles, bool kFastRate12, bool kApplySqRelu, bool kSplitK>
__global__ void __launch_bounds__(256) mistral5_exl3_nmajor_wmma_group_kernel(
    Exl3GroupDesc desc,
    const std::int8_t* __restrict__ act_codes,
    const float* __restrict__ act_scales,
    std::uint32_t rows,
    std::uint32_t k,
    std::uint32_t split_k,
    float* __restrict__ splitk_yprime,
    std::uint32_t* __restrict__ splitk_ctl,
    float clamp_scale,
    float inv_clamp_scale) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using int32x2_t = std::int32_t __attribute__((ext_vector_type(2)));
    using int32x8_t = std::int32_t __attribute__((ext_vector_type(8)));
    constexpr float kInvSqrt128 = 0.08838834764831844055f;
    union WmmaGroupSmem {
        int32x2_t xbuf[kMTiles * 16u * 16u];
        float acc[16u * 128u];
    };
    __shared__ __align__(16) WmmaGroupSmem smem;
    __shared__ float s_scales[kMTiles * 16u];
    __shared__ std::uint32_t s_is_last;

    const std::uint32_t g_nb = blockIdx.x;
    const std::uint32_t sp = kSplitK ? blockIdx.y : 0u;
    std::uint32_t item = 0u;
    while (item + 1u < desc.num_items && g_nb >= desc.nb_end[item]) ++item;
    const std::uint32_t nb_base = item == 0u ? 0u : desc.nb_end[item - 1u];
    const std::uint32_t nb = g_nb - nb_base;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t col = lane & 15u;
    const std::uint32_t half = lane >> 4u;

    const std::uint32_t groups = k >> 7u;
    const std::uint32_t splits = kSplitK ? desc.item_splits[item] : 1u;
    if (sp >= splits) return;
    const std::uint32_t groups_per_split = (groups + splits - 1u) / splits;
    const std::uint32_t g_begin = sp * groups_per_split;
    const std::uint32_t g_end = min(groups, g_begin + groups_per_split);

    const std::uint16_t* svh = desc.svh[item];
    const std::uint32_t* trellis = desc.trellis[item];
    bf16_t* out_base = desc.out[item];
    const std::uint32_t out_cols = desc.n_cols[item];
    const std::int8_t* item_codes = act_codes + static_cast<std::size_t>(item) * rows * k;
    const float* item_scales = act_scales + static_cast<std::size_t>(item) * rows * groups;

    const std::uint32_t nt = nb * 8u + wave;
    float accf[kMTiles][8];
    #pragma unroll
    for (std::uint32_t mt = 0u; mt < kMTiles; ++mt) {
        #pragma unroll
        for (std::uint32_t i = 0u; i < 8u; ++i) accf[mt][i] = 0.0f;
    }

    const std::uint32_t load_row = tid >> 3u;
    const std::uint32_t load_sub = tid & 7u;
    const bool load_valid = (load_row < kMTiles * 16u) && (load_row < rows);
    const std::uint32_t r_swiz = load_row & 15u;
    const std::uint32_t q0 = load_sub * 2u;

    if constexpr (kFastRate12) {
        using namespace ::shelf::kernel::exl3_detail::mul24;
        constexpr std::uint32_t kWords = 48u;
        constexpr std::uint32_t kGroupWords = 384u;
        const std::uint32_t* wp =
            trellis + (static_cast<std::size_t>(nt) * (k >> 4u) + static_cast<std::size_t>(g_begin) * 8u) * kWords + lane;
        for (std::uint32_t g = g_begin; g < g_end; ++g) {
            uint4 raw_x = make_uint4(0u, 0u, 0u, 0u);
            if (load_valid) {
                raw_x = *reinterpret_cast<const uint4*>(
                    item_codes + static_cast<std::size_t>(load_row) * k + g * 128u + load_sub * 16u);
            }
            float sc_load = 0.0f;
            if (tid < kMTiles * 16u && tid < rows) {
                sc_load = item_scales[static_cast<std::size_t>(tid) * groups + g];
            }
            std::uint32_t cf[12];
            #pragma unroll
            for (std::uint32_t wi = 0u; wi < 12u; ++wi) {
                cf[wi] = __builtin_nontemporal_load(wp + wi * 32u);
            }
            wp += kGroupWords;

            if (g != g_begin) __syncthreads();
            if (load_row < kMTiles * 16u) {
                smem.xbuf[load_row * 16u + (q0 ^ r_swiz)] =
                    int32x2_t{static_cast<std::int32_t>(raw_x.x), static_cast<std::int32_t>(raw_x.y)};
                smem.xbuf[load_row * 16u + ((q0 + 1u) ^ r_swiz)] =
                    int32x2_t{static_cast<std::int32_t>(raw_x.z), static_cast<std::int32_t>(raw_x.w)};
            }
            if (tid < kMTiles * 16u) {
                s_scales[tid] = sc_load;
            }
            __syncthreads();

            int32x8_t iacc[kMTiles];
            #pragma unroll
            for (std::uint32_t mt = 0u; mt < kMTiles; ++mt) {
                iacc[mt] = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }
            auto mma_tile = [&](std::uint32_t s, fast_i32x2_t bw) {
                const int32x2_t b{bw[0], bw[1]};
                const std::uint32_t swiz = (s * 2u + half) ^ col;
                #pragma unroll
                for (std::uint32_t mt = 0u; mt < kMTiles; ++mt) {
                    const int32x2_t a = smem.xbuf[(mt * 16u + col) * 16u + swiz];
                    iacc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, a, true, b, iacc[mt], false);
                }
            };
            mma_tile(0u, fast_decode_tile_rate12<false, true>(cf[0], cf[1], lane));
            mma_tile(1u, fast_decode_tile_rate12<true, true>(cf[1], cf[2], lane));
            mma_tile(2u, fast_decode_tile_rate12<false, true>(cf[3], cf[4], lane));
            mma_tile(3u, fast_decode_tile_rate12<true, true>(cf[4], cf[5], lane));
            mma_tile(4u, fast_decode_tile_rate12<false, true>(cf[6], cf[7], lane));
            mma_tile(5u, fast_decode_tile_rate12<true, true>(cf[7], cf[8], lane));
            mma_tile(6u, fast_decode_tile_rate12<false, true>(cf[9], cf[10], lane));
            mma_tile(7u, fast_decode_tile_rate12<true, true>(cf[10], cf[11], lane));

            #pragma unroll
            for (std::uint32_t mt = 0u; mt < kMTiles; ++mt) {
                #pragma unroll
                for (std::uint32_t i = 0u; i < 8u; ++i) {
                    accf[mt][i] += static_cast<float>(iacc[mt][i]) * s_scales[mt * 16u + half * 8u + i];
                }
            }
        }
    } else {
        using namespace ::shelf::kernel::exl3_detail::mul24;
        const std::uint32_t rate_x2 = desc.rate_x2[item];
        const std::uint32_t kWords = 4u * rate_x2;
        const std::uint32_t kBits = 128u * rate_x2;
        const std::uint32_t base_bit = (lane * 4u * rate_x2 + (rate_x2 >> 1u) + kBits - 16u) % kBits;
        const std::uint32_t off = base_bit & 31u;
        const std::uint32_t i0 = base_bit >> 5u;
        const std::uint32_t i1 = (i0 + 1u) % kWords;
        const std::uint32_t i2 = (i0 + 2u) % kWords;
        const std::uint32_t* tile_base = trellis + static_cast<std::size_t>(nt) * (k >> 4u) * kWords;

        for (std::uint32_t g = g_begin; g < g_end; ++g) {
            uint4 raw_x = make_uint4(0u, 0u, 0u, 0u);
            if (load_valid) {
                raw_x = *reinterpret_cast<const uint4*>(
                    item_codes + static_cast<std::size_t>(load_row) * k + g * 128u + load_sub * 16u);
            }
            float sc_load = 0.0f;
            if (tid < kMTiles * 16u && tid < rows) {
                sc_load = item_scales[static_cast<std::size_t>(tid) * groups + g];
            }
            if (g != g_begin) __syncthreads();
            if (load_row < kMTiles * 16u) {
                smem.xbuf[load_row * 16u + (q0 ^ r_swiz)] =
                    int32x2_t{static_cast<std::int32_t>(raw_x.x), static_cast<std::int32_t>(raw_x.y)};
                smem.xbuf[load_row * 16u + ((q0 + 1u) ^ r_swiz)] =
                    int32x2_t{static_cast<std::int32_t>(raw_x.z), static_cast<std::int32_t>(raw_x.w)};
            }
            if (tid < kMTiles * 16u) {
                s_scales[tid] = sc_load;
            }
            __syncthreads();

            int32x8_t iacc[kMTiles];
            #pragma unroll
            for (std::uint32_t mt = 0u; mt < kMTiles; ++mt) {
                iacc[mt] = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }
            for (std::uint32_t s = 0u; s < 8u; ++s) {
                const std::uint32_t* tile = tile_base + static_cast<std::size_t>(g * 8u + s) * kWords;
                const std::uint32_t w0 = tile[i0];
                const std::uint32_t w1 = tile[i1];
                const std::uint32_t w2 = load_w2_dynamic(tile, i2, off, rate_x2);
                const std::uint64_t u01 = prepare_dynamic_u01(w0, w1, w2, off);
                std::uint32_t p0 = 0u;
                std::uint32_t p1 = 0u;
                #pragma unroll
                for (std::uint32_t i = 0u; i < 4u; ++i) {
                    const std::uint32_t st = trellis_state_dynamic64(u01, w2, off, rate_x2, i);
                    const std::uint32_t b3 = __builtin_amdgcn_udot4(__umul24(st, 0xDCD12Du), 0x01010101u, 3u, false);
                    p0 |= (b3 >> 2u) << (i * 8u);
                }
                #pragma unroll
                for (std::uint32_t i = 0u; i < 4u; ++i) {
                    const std::uint32_t st = trellis_state_dynamic64(u01, w2, off, rate_x2, i + 4u);
                    const std::uint32_t b3 = __builtin_amdgcn_udot4(__umul24(st, 0xDCD12Du), 0x01010101u, 3u, false);
                    p1 |= (b3 >> 2u) << (i * 8u);
                }
                const int32x2_t b{
                    static_cast<std::int32_t>(p0 ^ 0x80808080u),
                    static_cast<std::int32_t>(p1 ^ 0x80808080u)};
                const std::uint32_t swiz = (s * 2u + half) ^ col;
                #pragma unroll
                for (std::uint32_t mt = 0u; mt < kMTiles; ++mt) {
                    const int32x2_t a = smem.xbuf[(mt * 16u + col) * 16u + swiz];
                    iacc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, a, true, b, iacc[mt], false);
                }
            }
            #pragma unroll
            for (std::uint32_t mt = 0u; mt < kMTiles; ++mt) {
                #pragma unroll
                for (std::uint32_t i = 0u; i < 8u; ++i) {
                    accf[mt][i] += static_cast<float>(iacc[mt][i]) * s_scales[mt * 16u + half * 8u + i];
                }
            }
        }
    }

    auto ep = [&](float v, std::uint16_t sv_bits) -> bf16_t {
        const bf16_t bf = f32_to_bf16_dev(v * kInvSqrt128 * fp16_bits_to_f32_ops(sv_bits));
        if constexpr (!kApplySqRelu) {
            return bf;
        } else {
            const float x = bf16_to_f32_dev(bf);
            if (!(x > 0.0f)) return bf16_t{0u};
            const float c = clamp_scale * tanhf(x * inv_clamp_scale);
            return f32_to_bf16_dev(c * c);
        }
    };

    if constexpr (kSplitK) {
        float* part_base = splitk_yprime +
            (static_cast<std::size_t>(g_nb) * split_k + sp) * (static_cast<std::size_t>(rows) * 128u);
        #pragma unroll
        for (std::uint32_t mt = 0u; mt < kMTiles; ++mt) {
            #pragma unroll
            for (std::uint32_t i = 0u; i < 8u; ++i) {
                const std::uint32_t r_global = mt * 16u + half * 8u + i;
                if (r_global < rows) {
                    part_base[static_cast<std::size_t>(r_global) * 128u + wave * 16u + col] =
                        accf[mt][i] * ::shelf::quantization::exl3::kExl3Int8GridStep;
                }
            }
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        if (tid == 0u) {
            const std::uint32_t done = __hip_atomic_fetch_add(
                splitk_ctl + g_nb, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = (done == splits - 1u) ? 1u : 0u;
        }
        __syncthreads();
        if (s_is_last == 0u) return;
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (tid == 0u) {
            __hip_atomic_store(splitk_ctl + g_nb, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }

        const std::uint32_t d = lane * 4u;
        const std::uint32_t n_off = nb * 128u + d;
        const uint2 sv = *reinterpret_cast<const uint2*>(svh + n_off);
        const std::uint16_t sv0 = static_cast<std::uint16_t>(sv.x & 0xffffu);
        const std::uint16_t sv1 = static_cast<std::uint16_t>(sv.x >> 16u);
        const std::uint16_t sv2 = static_cast<std::uint16_t>(sv.y & 0xffffu);
        const std::uint16_t sv3 = static_cast<std::uint16_t>(sv.y >> 16u);
        for (std::uint32_t r = wave; r < rows; r += 8u) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            for (std::uint32_t ksp = 0u; ksp < splits; ++ksp) {
                const float* p = splitk_yprime +
                    (static_cast<std::size_t>(g_nb) * split_k + ksp) * (static_cast<std::size_t>(rows) * 128u) +
                    static_cast<std::size_t>(r) * 128u + d;
                const float4 fv = *reinterpret_cast<const float4*>(p);
                v0 += fv.x;
                v1 += fv.y;
                v2 += fv.z;
                v3 += fv.w;
            }
            ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
            const std::uint32_t b0 = ep(v0, sv0).data;
            const std::uint32_t b1 = ep(v1, sv1).data;
            const std::uint32_t b2 = ep(v2, sv2).data;
            const std::uint32_t b3 = ep(v3, sv3).data;
            *reinterpret_cast<uint2*>(out_base + static_cast<std::size_t>(r) * out_cols + n_off) =
                make_uint2(b0 | (b1 << 16u), b2 | (b3 << 16u));
        }
    } else {
        const std::uint32_t d = lane * 4u;
        const std::uint32_t n_off = nb * 128u + d;
        const uint2 sv = *reinterpret_cast<const uint2*>(svh + n_off);
        const std::uint16_t sv0 = static_cast<std::uint16_t>(sv.x & 0xffffu);
        const std::uint16_t sv1 = static_cast<std::uint16_t>(sv.x >> 16u);
        const std::uint16_t sv2 = static_cast<std::uint16_t>(sv.y & 0xffffu);
        const std::uint16_t sv3 = static_cast<std::uint16_t>(sv.y >> 16u);
        const std::uint32_t c_store = (wave * 16u + col) ^ (half << 4u);

        #pragma unroll
        for (std::uint32_t mt = 0u; mt < kMTiles; ++mt) {
            __syncthreads();
            #pragma unroll
            for (std::uint32_t i = 0u; i < 8u; ++i) {
                smem.acc[(half * 8u + i) * 128u + c_store] =
                    accf[mt][i] * ::shelf::quantization::exl3::kExl3Int8GridStep;
            }
            __syncthreads();
            #pragma unroll
            for (std::uint32_t ri = 0u; ri < 2u; ++ri) {
                const std::uint32_t r_local = wave * 2u + ri;
                const std::uint32_t r_global = mt * 16u + r_local;
                if (r_global >= rows) continue;
                const float4 vv = *reinterpret_cast<const float4*>(
                    &smem.acc[r_local * 128u + (d ^ ((r_local & 8u) << 1u))]);
                float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
                const std::uint32_t b0 = ep(v0, sv0).data;
                const std::uint32_t b1 = ep(v1, sv1).data;
                const std::uint32_t b2 = ep(v2, sv2).data;
                const std::uint32_t b3 = ep(v3, sv3).data;
                *reinterpret_cast<uint2*>(out_base + static_cast<std::size_t>(r_global) * out_cols + n_off) =
                    make_uint2(b0 | (b1 << 16u), b2 | (b3 << 16u));
            }
        }
    }
#else
    (void)desc; (void)act_codes; (void)act_scales; (void)rows; (void)k;
    (void)split_k; (void)splitk_yprime; (void)splitk_ctl; (void)clamp_scale; (void)inv_clamp_scale;
#endif
}

template <std::uint32_t kRows>
__global__ void __launch_bounds__(256) mistral5_bf16_dual_small_linear_kernel(
    const bf16_t* __restrict__ w0,
    std::uint32_t n0,
    bf16_t* __restrict__ out0,
    const bf16_t* __restrict__ w1,
    std::uint32_t n1,
    bf16_t* __restrict__ out1,
    const bf16_t* __restrict__ input,
    std::uint32_t in_features) {
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t g_col = blockIdx.x * 8u + wave;
    if (g_col >= n0 + n1) return;
    const bool is_second = g_col >= n0;
    const std::uint32_t col = is_second ? (g_col - n0) : g_col;
    const bf16_t* w_row = (is_second ? w1 : w0) + static_cast<std::size_t>(col) * in_features;
    bf16_t* out_base = is_second ? out1 : out0;
    const std::uint32_t out_stride = is_second ? n1 : n0;

    float acc[kRows];
    #pragma unroll
    for (std::uint32_t r = 0u; r < kRows; ++r) acc[r] = 0.0f;

    const std::uint32_t vec_end = in_features & ~7u;
    for (std::uint32_t k = lane * 8u; k < vec_end; k += 256u) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
        const float wf[8] = {
            bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(wv.x & 0xffffu)}),
            bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(wv.x >> 16u)}),
            bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(wv.y & 0xffffu)}),
            bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(wv.y >> 16u)}),
            bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(wv.z & 0xffffu)}),
            bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(wv.z >> 16u)}),
            bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(wv.w & 0xffffu)}),
            bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(wv.w >> 16u)}),
        };
        #pragma unroll
        for (std::uint32_t r = 0u; r < kRows; ++r) {
            const uint4 xv = *reinterpret_cast<const uint4*>(
                input + static_cast<std::size_t>(r) * in_features + k);
            acc[r] = fmaf(wf[0], bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(xv.x & 0xffffu)}), acc[r]);
            acc[r] = fmaf(wf[1], bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(xv.x >> 16u)}), acc[r]);
            acc[r] = fmaf(wf[2], bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(xv.y & 0xffffu)}), acc[r]);
            acc[r] = fmaf(wf[3], bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(xv.y >> 16u)}), acc[r]);
            acc[r] = fmaf(wf[4], bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(xv.z & 0xffffu)}), acc[r]);
            acc[r] = fmaf(wf[5], bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(xv.z >> 16u)}), acc[r]);
            acc[r] = fmaf(wf[6], bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(xv.w & 0xffffu)}), acc[r]);
            acc[r] = fmaf(wf[7], bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(xv.w >> 16u)}), acc[r]);
        }
    }
    for (std::uint32_t k = vec_end + lane; k < in_features; k += 32u) {
        const float wf = bf16_to_f32_dev(w_row[k]);
        #pragma unroll
        for (std::uint32_t r = 0u; r < kRows; ++r) {
            acc[r] = fmaf(wf, bf16_to_f32_dev(input[static_cast<std::size_t>(r) * in_features + k]), acc[r]);
        }
    }
    #pragma unroll
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        const float sum = wave32_sum(acc[r]);
        if (lane == 0u) {
            out_base[static_cast<std::size_t>(r) * out_stride + col] = f32_to_bf16_dev(sum);
        }
    }
}

__device__ __forceinline__ float bf16_fdot2_acc(std::uint32_t a, std::uint32_t b, float acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using Short2 = short __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2_f32_bf16(
        __builtin_bit_cast(Short2, a), __builtin_bit_cast(Short2, b), acc, false);
#else
    acc = fmaf(
        bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(a & 0xffffu)}),
        bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(b & 0xffffu)}),
        acc);
    return fmaf(
        bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(a >> 16u)}),
        bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(b >> 16u)}),
        acc);
#endif
}

template <std::uint32_t kRows>
__global__ void __launch_bounds__(256) mistral5_bf16_dual_mixed_linear_kernel(
    const bf16_t* __restrict__ w0,
    std::uint32_t n0,
    float* __restrict__ out0_f32,
    const bf16_t* __restrict__ w1,
    std::uint32_t n1,
    bf16_t* __restrict__ out1_bf16,
    const bf16_t* __restrict__ input,
    std::uint32_t in_features) {
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t vec_cols = in_features >> 3u;

    extern __shared__ __align__(16) uint4 s_in[];
    const uint4* in_v = reinterpret_cast<const uint4*>(input);
    const std::uint32_t total_in_v = kRows * vec_cols;
    for (std::uint32_t i = tid; i < total_in_v; i += 256u) {
        s_in[i] = in_v[i];
    }
    __syncthreads();

    const std::uint32_t g_col = blockIdx.x * 8u + wave;
    if (g_col >= n0 + n1) return;
    const bool is_second = g_col >= n0;
    const std::uint32_t col = is_second ? (g_col - n0) : g_col;
    const bf16_t* w_row = (is_second ? w1 : w0) + static_cast<std::size_t>(col) * in_features;

    float acc[kRows];
    #pragma unroll
    for (std::uint32_t r = 0u; r < kRows; ++r) acc[r] = 0.0f;

    const uint4* w_v = reinterpret_cast<const uint4*>(w_row);
    for (std::uint32_t v = lane; v < vec_cols; v += 32u) {
        const uint4 wv = w_v[v];
        #pragma unroll
        for (std::uint32_t r = 0u; r < kRows; ++r) {
            const uint4 xv = s_in[static_cast<std::size_t>(r) * vec_cols + v];
            acc[r] = bf16_fdot2_acc(wv.x, xv.x, acc[r]);
            acc[r] = bf16_fdot2_acc(wv.y, xv.y, acc[r]);
            acc[r] = bf16_fdot2_acc(wv.z, xv.z, acc[r]);
            acc[r] = bf16_fdot2_acc(wv.w, xv.w, acc[r]);
        }
    }
    #pragma unroll
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        const float sum = wave32_sum(acc[r]);
        if (lane == 0u) {
            if (is_second) {
                out1_bf16[static_cast<std::size_t>(r) * n1 + col] = f32_to_bf16_dev(sum);
            } else {
                out0_f32[static_cast<std::size_t>(r) * n0 + col] = sum;
            }
        }
    }
}

__device__ __forceinline__ bool ops_top2_better(
    float va, std::int32_t ia, float vb, std::int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void ops_top2_insert(
    float val, std::int32_t id,
    float& v0, std::int32_t& i0,
    float& v1, std::int32_t& i1) {
    if (id < 0) return;
    if (i0 < 0 || ops_top2_better(val, id, v0, i0)) {
        if (id != i0) {
            v1 = v0;
            i1 = i0;
        }
        v0 = val;
        i0 = id;
    } else if (id != i0 && (i1 < 0 || ops_top2_better(val, id, v1, i1))) {
        v1 = val;
        i1 = id;
    }
}

constexpr std::uint32_t kLmHeadPersistBlocks = 256u;

template <std::uint32_t kRows, bool kInt8W32>
__global__ void __launch_bounds__(256) mistral5_lm_head_fused_top2_stage1_kernel(
    const bf16_t* __restrict__ hidden,
    const std::uint8_t* __restrict__ w_codes,
    const fp16_t* __restrict__ w_scales,
    const bf16_t* __restrict__ w_bf16,
    float* __restrict__ partial_vals,
    std::int32_t* __restrict__ partial_ids,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    std::uint32_t k) {
    extern __shared__ __align__(16) bf16_t s_hidden[];
    __shared__ float s_v0[kRows][8];
    __shared__ std::int32_t s_i0[kRows][8];
    __shared__ float s_v1[kRows][8];
    __shared__ std::int32_t s_i1[kRows][8];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const std::uint32_t h_u4 = (kRows * k) >> 3u;
    for (std::uint32_t i = tid; i < h_u4; i += 256u) {
        reinterpret_cast<uint4*>(s_hidden)[i] = reinterpret_cast<const uint4*>(hidden)[i];
    }
    __syncthreads();

    float v0[kRows];
    std::int32_t i0[kRows];
    float v1[kRows];
    std::int32_t i1[kRows];
    #pragma unroll
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        v0[r] = -3.402823466e+38f;
        i0[r] = -1;
        v1[r] = -3.402823466e+38f;
        i1[r] = -1;
    }

    const std::uint32_t stride_v = gridDim.x * 8u;
    const std::uint32_t k_blocks = k >> 5u;
    for (std::uint32_t v = blockIdx.x * 8u + wave; v < local_vocab; v += stride_v) {
        float acc[kRows];
        #pragma unroll
        for (std::uint32_t r = 0u; r < kRows; ++r) acc[r] = 0.0f;

        if constexpr (kInt8W32) {
            const std::uint32_t* crow =
                reinterpret_cast<const std::uint32_t*>(w_codes + static_cast<std::size_t>(v) * k);
            const fp16_t* srow = w_scales + static_cast<std::size_t>(v) * k_blocks;
            for (std::uint32_t base = 0u; base < k; base += 128u) {
                const std::uint32_t off = base + lane * 4u;
                const std::uint32_t packed = __builtin_nontemporal_load(crow + (off >> 2u));
                const float sc = static_cast<float>(srow[off >> 5u].value);
                const float w0 = static_cast<float>(static_cast<std::int8_t>(packed & 0xffu)) * sc;
                const float w1 = static_cast<float>(static_cast<std::int8_t>((packed >> 8u) & 0xffu)) * sc;
                const float w2 = static_cast<float>(static_cast<std::int8_t>((packed >> 16u) & 0xffu)) * sc;
                const float w3 = static_cast<float>(static_cast<std::int8_t>((packed >> 24u) & 0xffu)) * sc;
                #pragma unroll
                for (std::uint32_t r = 0u; r < kRows; ++r) {
                    const uint2 hv = *reinterpret_cast<const uint2*>(
                        s_hidden + static_cast<std::size_t>(r) * k + off);
                    acc[r] = fmaf(w0, bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(hv.x & 0xffffu)}), acc[r]);
                    acc[r] = fmaf(w1, bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(hv.x >> 16u)}), acc[r]);
                    acc[r] = fmaf(w2, bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(hv.y & 0xffffu)}), acc[r]);
                    acc[r] = fmaf(w3, bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(hv.y >> 16u)}), acc[r]);
                }
            }
        } else {
            const std::uint32_t* wrow =
                reinterpret_cast<const std::uint32_t*>(w_bf16 + static_cast<std::size_t>(v) * k);
            for (std::uint32_t base = 0u; base < k; base += 128u) {
                const std::uint32_t off = base + lane * 4u;
                const std::uint32_t wx = __builtin_nontemporal_load(wrow + (off >> 1u) + 0u);
                const std::uint32_t wy = __builtin_nontemporal_load(wrow + (off >> 1u) + 1u);
                const float w0 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(wx & 0xffffu)});
                const float w1 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(wx >> 16u)});
                const float w2 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(wy & 0xffffu)});
                const float w3 = bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(wy >> 16u)});
                #pragma unroll
                for (std::uint32_t r = 0u; r < kRows; ++r) {
                    const uint2 hv = *reinterpret_cast<const uint2*>(
                        s_hidden + static_cast<std::size_t>(r) * k + off);
                    acc[r] = fmaf(w0, bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(hv.x & 0xffffu)}), acc[r]);
                    acc[r] = fmaf(w1, bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(hv.x >> 16u)}), acc[r]);
                    acc[r] = fmaf(w2, bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(hv.y & 0xffffu)}), acc[r]);
                    acc[r] = fmaf(w3, bf16_to_f32_dev(bf16_t{static_cast<std::uint16_t>(hv.y >> 16u)}), acc[r]);
                }
            }
        }

        const std::int32_t gid = static_cast<std::int32_t>(vocab_offset + v);
        #pragma unroll
        for (std::uint32_t r = 0u; r < kRows; ++r) {
            const float sum = wave32_sum(acc[r]);
            if (lane == 0u) {
                ops_top2_insert(isfinite(sum) ? sum : __uint_as_float(0x7f800000u), gid, v0[r], i0[r], v1[r], i1[r]);
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (std::uint32_t r = 0u; r < kRows; ++r) {
            s_v0[r][wave] = v0[r];
            s_i0[r][wave] = i0[r];
            s_v1[r][wave] = v1[r];
            s_i1[r][wave] = i1[r];
        }
    }
    __syncthreads();

    if (tid < kRows) {
        const std::uint32_t r = tid;
        float bv0 = -3.402823466e+38f;
        std::int32_t bi0 = -1;
        float bv1 = -3.402823466e+38f;
        std::int32_t bi1 = -1;
        #pragma unroll
        for (std::uint32_t w = 0u; w < 8u; ++w) {
            ops_top2_insert(s_v0[r][w], s_i0[r][w], bv0, bi0, bv1, bi1);
            ops_top2_insert(s_v1[r][w], s_i1[r][w], bv0, bi0, bv1, bi1);
        }
        const std::size_t idx = (static_cast<std::size_t>(r) * gridDim.x + blockIdx.x) * 2u;
        partial_vals[idx + 0u] = bv0;
        partial_vals[idx + 1u] = bv1;
        partial_ids[idx + 0u] = bi0;
        partial_ids[idx + 1u] = bi1;
    }
}

__global__ void __launch_bounds__(256) mistral5_lm_head_fused_top2_stage2_kernel(
    const float* __restrict__ partial_vals,
    const std::int32_t* __restrict__ partial_ids,
    float* __restrict__ out_vals,
    std::int32_t* __restrict__ out_ids,
    std::uint32_t num_blocks,
    std::uint32_t top2_mode) {
    __shared__ float s_v0[256];
    __shared__ std::int32_t s_i0[256];
    __shared__ float s_v1[256];
    __shared__ std::int32_t s_i1[256];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::size_t base = static_cast<std::size_t>(row) * num_blocks * 2u;

    if (tid < num_blocks) {
        s_v0[tid] = partial_vals[base + tid * 2u + 0u];
        s_i0[tid] = partial_ids[base + tid * 2u + 0u];
        s_v1[tid] = partial_vals[base + tid * 2u + 1u];
        s_i1[tid] = partial_ids[base + tid * 2u + 1u];
    } else {
        s_v0[tid] = -3.402823466e+38f;
        s_i0[tid] = -1;
        s_v1[tid] = -3.402823466e+38f;
        s_i1[tid] = -1;
    }
    __syncthreads();

    for (std::uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float bv0 = s_v0[tid];
            std::int32_t bi0 = s_i0[tid];
            float bv1 = s_v1[tid];
            std::int32_t bi1 = s_i1[tid];
            ops_top2_insert(s_v0[tid + stride], s_i0[tid + stride], bv0, bi0, bv1, bi1);
            ops_top2_insert(s_v1[tid + stride], s_i1[tid + stride], bv0, bi0, bv1, bi1);
            s_v0[tid] = bv0;
            s_i0[tid] = bi0;
            s_v1[tid] = bv1;
            s_i1[tid] = bi1;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        if (!isfinite(s_v0[0])) {
            const auto index = top2_mode ? 2u * row : row;
            out_vals[index] = __uint_as_float(0x7fc00000u);
            out_ids[index] = -1;
            if (top2_mode) {
                out_vals[index + 1u] = out_vals[index];
                out_ids[index + 1u] = -1;
            }
            return;
        }
        if (top2_mode != 0u) {
            out_vals[static_cast<std::size_t>(row) * 2u + 0u] = s_v0[0];
            out_vals[static_cast<std::size_t>(row) * 2u + 1u] = s_v1[0];
            out_ids[static_cast<std::size_t>(row) * 2u + 0u] = s_i0[0];
            out_ids[static_cast<std::size_t>(row) * 2u + 1u] = s_i1[0];
        } else {
            out_vals[row] = s_v0[0];
            out_ids[row] = s_i0[0];
        }
    }
}

#if defined(__HIP_DEVICE_COMPILE__)
using bf16_short8_t = short __attribute__((ext_vector_type(8)));

__device__ __forceinline__ bf16_short8_t w32_codes_to_bf16x8(const uint2 raw) {
    const std::uint32_t words[2] = {raw.x, raw.y};
    bf16_short8_t out;
    #pragma unroll
    for (std::uint32_t i = 0u; i < 8u; ++i) {
        const std::int8_t c = static_cast<std::int8_t>(
            (words[i >> 2u] >> (8u * (i & 3u))) & 0xffu);
        out[i] = static_cast<short>(__float_as_uint(static_cast<float>(c)) >> 16u);
    }
    return out;
}

__device__ __forceinline__ void w32_scales_to_f32_4(const uint2 raw, float* out) {
    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
    const f16x2_t p0 = __builtin_bit_cast(f16x2_t, raw.x);
    const f16x2_t p1 = __builtin_bit_cast(f16x2_t, raw.y);
    out[0] = static_cast<float>(p0[0]);
    out[1] = static_cast<float>(p0[1]);
    out[2] = static_cast<float>(p1[0]);
    out[3] = static_cast<float>(p1[1]);
}

__device__ __forceinline__ void w32_scales_to_f32_8(const uint4 raw, float* out) {
    w32_scales_to_f32_4(uint2{raw.x, raw.y}, out);
    w32_scales_to_f32_4(uint2{raw.z, raw.w}, out + 4u);
}
#endif

template <std::uint32_t kMTiles, std::uint32_t kKc>
__global__ void __launch_bounds__(256) mistral5_lm_head_int8_w32_wmma_fused_top2_stage1_kernel(
    const bf16_t* __restrict__ hidden,
    const std::uint8_t* __restrict__ w_codes,
    const fp16_t* __restrict__ w_scales,
    float* __restrict__ partial_vals,
    std::int32_t* __restrict__ partial_ids,
    std::uint32_t rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    std::uint32_t k) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using short8_t = short __attribute__((ext_vector_type(8)));
    using f32x8_t = float __attribute__((ext_vector_type(8)));
    constexpr std::uint32_t kTileM = kMTiles * 16u;
    constexpr std::uint32_t kTileN = 128u;
    constexpr std::uint32_t kBlocksPerChunk = kKc / 32u;
    constexpr std::uint32_t kPitch = kKc + 8u;
    static_assert(kBlocksPerChunk == 4u || kBlocksPerChunk == 8u, "kKc must be 128 or 256");

    __shared__ __align__(16) bf16_t stage[kTileM * kPitch];
    __shared__ float r_v0[kTileM][8];
    __shared__ std::int32_t r_i0[kTileM][8];
    __shared__ float r_v1[kTileM][8];
    __shared__ std::int32_t r_i1[kTileM][8];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t lane16 = lane & 15u;
    const std::uint32_t half = lane >> 4u;
    const std::uint32_t a_shift = half * 8u;
    const std::uint32_t code_shift = half * 16u;
    const std::uint32_t k_blocks = k >> 5u;

    for (std::uint32_t i = tid; i < kTileM * 8u; i += 256u) {
        const std::uint32_t r = i >> 3u;
        const std::uint32_t w = i & 7u;
        r_v0[r][w] = -3.402823466e+38f;
        r_i0[r][w] = -1;
        r_v1[r][w] = -3.402823466e+38f;
        r_i1[r][w] = -1;
    }
    __syncthreads();

    const std::uint32_t stride_v = gridDim.x * kTileN;
    for (std::uint32_t v0 = blockIdx.x * kTileN; v0 < local_vocab; v0 += stride_v) {
        const std::uint32_t vrow = v0 + wave * 16u + lane16;
        const std::uint32_t vrow_safe = (vrow < local_vocab) ? vrow : (local_vocab - 1u);
        const std::uint8_t* __restrict__ code_row = w_codes + static_cast<std::size_t>(vrow_safe) * k;
        const fp16_t* __restrict__ scale_row = w_scales + static_cast<std::size_t>(vrow_safe) * k_blocks;

        f32x8_t acc[kMTiles];
        #pragma unroll
        for (std::uint32_t mt = 0u; mt < kMTiles; ++mt) {
            acc[mt] = f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        for (std::uint32_t k0 = 0u; k0 < k; k0 += kKc) {
            __syncthreads();
            constexpr std::uint32_t kStageChunks = kTileM * kBlocksPerChunk * 4u;
            for (std::uint32_t i = tid; i < kStageChunks; i += 256u) {
                const std::uint32_t slot = i & 3u;
                const std::uint32_t block = (i >> 2u) % kBlocksPerChunk;
                const std::uint32_t r = (i >> 2u) / kBlocksPerChunk;
                bf16_t* dst = stage + r * kPitch + (2u * block + (slot & 1u)) * 16u + (slot >> 1u) * 8u;
                if (r < rows) {
                    const bf16_t* src = hidden + static_cast<std::size_t>(r) * k + k0 + block * 32u + slot * 8u;
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
                } else {
                    *reinterpret_cast<uint4*>(dst) = uint4{0u, 0u, 0u, 0u};
                }
            }
            __syncthreads();

            float scale[kBlocksPerChunk];
            if constexpr (kBlocksPerChunk == 8u) {
                w32_scales_to_f32_8(
                    *reinterpret_cast<const uint4*>(scale_row + (k0 >> 5u)), scale);
            } else {
                w32_scales_to_f32_4(
                    *reinterpret_cast<const uint2*>(scale_row + (k0 >> 5u)), scale);
            }

            for (std::uint32_t group = 0u; group < kBlocksPerChunk; group += 4u) {
                uint4 raw[4];
                #pragma unroll
                for (std::uint32_t u = 0u; u < 4u; ++u) {
                    raw[u] = *reinterpret_cast<const uint4*>(
                        code_row + k0 + (group + u) * 32u + code_shift);
                }
                #pragma unroll
                for (std::uint32_t u = 0u; u < 4u; ++u) {
                    const short8_t b0 = w32_codes_to_bf16x8(uint2{raw[u].x, raw[u].y});
                    const short8_t b1 = w32_codes_to_bf16x8(uint2{raw[u].z, raw[u].w});
                    const std::uint32_t base = (group + u) * 32u + a_shift;
                    const float s = scale[group + u];
                    const f32x8_t zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (std::uint32_t mt = 0u; mt < kMTiles; ++mt) {
                        const bf16_t* row_ptr = stage + (mt * 16u + lane16) * kPitch + base;
                        const short8_t a0 = *reinterpret_cast<const short8_t*>(row_ptr);
                        const short8_t a1 = *reinterpret_cast<const short8_t*>(row_ptr + 16u);
                        f32x8_t step = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, zero);
                        step = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, step);
                        #pragma unroll
                        for (std::uint32_t j = 0u; j < 8u; ++j) {
                            acc[mt][j] = __builtin_fmaf(step[j], s, acc[mt][j]);
                        }
                    }
                }
            }
        }

        const bool v_valid = (vrow < local_vocab);
        const std::int32_t gid = v_valid ? static_cast<std::int32_t>(vocab_offset + vrow) : -1;
        #pragma unroll
        for (std::uint32_t mt = 0u; mt < kMTiles; ++mt) {
            #pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                const std::uint32_t r = mt * 16u + half * 8u + j;
                const float score = acc[mt][j];
                float tv0 = v_valid ? (isfinite(score) ? score : __uint_as_float(0x7f800000u)) : -3.402823466e+38f;
                std::int32_t ti0 = gid;
                float tv1 = -3.402823466e+38f;
                std::int32_t ti1 = -1;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    const float ov0 = __shfl_xor(tv0, off, 32);
                    const std::int32_t oi0 = __shfl_xor(ti0, off, 32);
                    const float ov1 = __shfl_xor(tv1, off, 32);
                    const std::int32_t oi1 = __shfl_xor(ti1, off, 32);
                    ops_top2_insert(ov0, oi0, tv0, ti0, tv1, ti1);
                    ops_top2_insert(ov1, oi1, tv0, ti0, tv1, ti1);
                }
                if (lane16 == 0u && r < rows) {
                    float bv0 = r_v0[r][wave];
                    std::int32_t bi0 = r_i0[r][wave];
                    float bv1 = r_v1[r][wave];
                    std::int32_t bi1 = r_i1[r][wave];
                    ops_top2_insert(tv0, ti0, bv0, bi0, bv1, bi1);
                    ops_top2_insert(tv1, ti1, bv0, bi0, bv1, bi1);
                    r_v0[r][wave] = bv0;
                    r_i0[r][wave] = bi0;
                    r_v1[r][wave] = bv1;
                    r_i1[r][wave] = bi1;
                }
            }
        }
    }
    __syncthreads();

    if (tid < rows) {
        const std::uint32_t r = tid;
        float bv0 = -3.402823466e+38f;
        std::int32_t bi0 = -1;
        float bv1 = -3.402823466e+38f;
        std::int32_t bi1 = -1;
        #pragma unroll
        for (std::uint32_t w = 0u; w < 8u; ++w) {
            ops_top2_insert(r_v0[r][w], r_i0[r][w], bv0, bi0, bv1, bi1);
            ops_top2_insert(r_v1[r][w], r_i1[r][w], bv0, bi0, bv1, bi1);
        }
        const std::size_t idx = (static_cast<std::size_t>(r) * gridDim.x + blockIdx.x) * 2u;
        partial_vals[idx + 0u] = bv0;
        partial_vals[idx + 1u] = bv1;
        partial_ids[idx + 0u] = bi0;
        partial_ids[idx + 1u] = bi1;
    }
#else
    (void)hidden; (void)w_codes; (void)w_scales; (void)partial_vals; (void)partial_ids;
    (void)rows; (void)local_vocab; (void)vocab_offset; (void)k;
#endif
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
    hipStream_t stream,
    const bf16_t* peer_update) {
    if (rows == 0u || dim == 0u) return hipSuccess;
    const bool has_write = (update != nullptr);
    const bool has_peer = has_write && (peer_update != nullptr);
    const bool has_read1 = (read1_out != nullptr && read1_logit != nullptr && norm1_weight != nullptr);
    const bool has_read2 = (read2_out != nullptr && read2_logit != nullptr && norm2_weight != nullptr);
    if (!has_read1) {
        if (!has_write) return hipSuccess;
        if (has_peer) return hipErrorInvalidValue;
        return launch_wr_write(
            residual_streams, update, extra_update, write_logit, retention_logit,
            max_forget, rows, dim, num_streams, stream);
    }
    const bool can_vec4 =
        (dim % 4u) == 0u && dim <= 4096u && num_streams <= 8u &&
        ((reinterpret_cast<std::uintptr_t>(residual_streams) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(norm1_weight) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(read1_out) & 7u) == 0u) &&
        (!has_write || ((reinterpret_cast<std::uintptr_t>(update) & 7u) == 0u)) &&
        (!has_peer || ((reinterpret_cast<std::uintptr_t>(peer_update) & 7u) == 0u)) &&
        (!has_write || extra_update == nullptr || ((reinterpret_cast<std::uintptr_t>(extra_update) & 7u) == 0u)) &&
        (!has_read2 || (((reinterpret_cast<std::uintptr_t>(norm2_weight) |
                          reinterpret_cast<std::uintptr_t>(read2_out)) & 7u) == 0u));
    if (can_vec4) {
        auto dispatch_vec = [&](auto tag_w, auto tag_p, auto tag_r2, auto tag_s) -> hipError_t {
            hipLaunchKernelGGL(
                (mistral5_wr_write_fused_read_rms_vec4_kernel<
                    decltype(tag_w)::value, decltype(tag_p)::value,
                    decltype(tag_r2)::value, decltype(tag_s)::value>),
                dim3(rows), dim3(256u), 0u, stream,
                residual_streams, update, peer_update, extra_update, write_logit, retention_logit,
                max_forget, read1_logit, norm1_weight, read1_out,
                read2_logit, norm2_weight, read2_out, dim, num_streams, eps);
            return hipGetLastError();
        };
        auto dispatch_s = [&](auto tag_w, auto tag_p, auto tag_r2) -> hipError_t {
            if (num_streams == 3u) {
                return dispatch_vec(tag_w, tag_p, tag_r2, std::integral_constant<std::uint32_t, 3u>{});
            }
            return dispatch_vec(tag_w, tag_p, tag_r2, std::integral_constant<std::uint32_t, 0u>{});
        };
        auto dispatch_r2 = [&](auto tag_w, auto tag_p) -> hipError_t {
            return has_read2 ? dispatch_s(tag_w, tag_p, std::true_type{})
                             : dispatch_s(tag_w, tag_p, std::false_type{});
        };
        if (has_write) {
            return has_peer ? dispatch_r2(std::true_type{}, std::true_type{})
                            : dispatch_r2(std::true_type{}, std::false_type{});
        }
        return dispatch_r2(std::false_type{}, std::false_type{});
    }
    const bool use_lds = (dim <= 4096u);
    auto dispatch = [&](auto tag_w, auto tag_r2, auto tag_lds) -> hipError_t {
        hipLaunchKernelGGL(
            (mistral5_wr_write_fused_read_rms_kernel<
                decltype(tag_w)::value, decltype(tag_r2)::value, decltype(tag_lds)::value>),
            dim3(rows), dim3(256u), 0u, stream,
            residual_streams, update, peer_update, extra_update, write_logit, retention_logit,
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
    if (aligned16 && (in_features % 32u == 0u) && rows >= 32u) {
        if (rows >= 128u && out_features >= 128u) {
            const dim3 grid((out_features + 127u) / 128u, (rows + 127u) / 128u, 1u);
            if (output_f32) {
                hipLaunchKernelGGL(
                    (mistral5_bf16_wmma_tiled_kernel<128u, 128u, 4u, 2u, true>),
                    grid, dim3(256u), 0u, stream, weight, input, output, rows, out_features, in_features);
            } else {
                hipLaunchKernelGGL(
                    (mistral5_bf16_wmma_tiled_kernel<128u, 128u, 4u, 2u, false>),
                    grid, dim3(256u), 0u, stream, weight, input, output, rows, out_features, in_features);
            }
            return hipGetLastError();
        }
        if (out_features >= 128u) {
            const dim3 grid((out_features + 127u) / 128u, (rows + 63u) / 64u, 1u);
            if (output_f32) {
                hipLaunchKernelGGL(
                    (mistral5_bf16_wmma_tiled_kernel<64u, 128u, 2u, 4u, true>),
                    grid, dim3(256u), 0u, stream, weight, input, output, rows, out_features, in_features);
            } else {
                hipLaunchKernelGGL(
                    (mistral5_bf16_wmma_tiled_kernel<64u, 128u, 2u, 4u, false>),
                    grid, dim3(256u), 0u, stream, weight, input, output, rows, out_features, in_features);
            }
            return hipGetLastError();
        }
        const dim3 grid((out_features + 63u) / 64u, (rows + 63u) / 64u, 1u);
        if (output_f32) {
            hipLaunchKernelGGL(
                (mistral5_bf16_wmma_tiled_kernel<64u, 64u, 2u, 2u, true>),
                grid, dim3(128u), 0u, stream, weight, input, output, rows, out_features, in_features);
        } else {
            hipLaunchKernelGGL(
                (mistral5_bf16_wmma_tiled_kernel<64u, 64u, 2u, 2u, false>),
                grid, dim3(128u), 0u, stream, weight, input, output, rows, out_features, in_features);
        }
        return hipGetLastError();
    }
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
    if (batched_target && mat.format == MatrixStorageFormat::Bf16 &&
        (output_f32 || rows > 2u * kernel::kBf16GemmExactRowsKernelMax) &&
        rows >= (mat.rows >= kernel::kBf16GemmSmallMWideMinOutFeatures ? 16u : 8u) &&
        rows <= kMistral5MaxBatchRows && mat.rows >= 512u &&
        mat.cols >= 768u && mat.cols % kernel::kBf16GemmSmallMKChunk == 0u &&
        ((reinterpret_cast<std::uintptr_t>(mat.data) | reinterpret_cast<std::uintptr_t>(input)) & 15u) == 0u) {
        return kernel::launch_gemm_bf16(
            kernel::bf16_smallm_config(rows, mat.rows), static_cast<const bf16_t*>(mat.data),
            input, output, output_f32 ? kernel::Bf16GemmOutputDType::F32 : kernel::Bf16GemmOutputDType::BF16,
            rows, mat.rows, mat.cols, mat.cols, mat.rows, stream);
    }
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
        const std::uint32_t ctl_words = (n / 128u) * 3u;
        const bool gemmd_rate_ok = mat.exl3_row_blocks != nullptr ||
            (mat.exl3_half ? (mat.exl3_ka >= 2u && mat.exl3_ka <= 4u)
                           : (mat.exl3_ka == 4u || mat.exl3_ka == 5u || mat.exl3_ka == 6u));
        const bool use_prefill_gemmd =
            !output_f32 && !batched_target && rows >= 32u && gemmd_rate_ok &&
            ws.exl3_dense != nullptr && ws.exl3_ctl != nullptr &&
            ws.exl3_dense_bytes >= static_cast<std::size_t>(n) * k &&
            ws.exl3_ctl_words >= ctl_words &&
            ((reinterpret_cast<std::uintptr_t>(input) & 7u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(ws.exl3_act_codes) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(ws.exl3_dense) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(mat.exl3_svh) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(mat.exl3_trellis) & 3u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(output) & 3u) == 0u);
        if (use_prefill_gemmd) {
            hipError_t err = hipMemsetAsync(
                ws.exl3_ctl, 0, static_cast<std::size_t>(ctl_words) * sizeof(std::uint32_t), stream);
            if (err != hipSuccess) return err;
            err = kernel::launch_exl3_mul24_rotate_quantize(
                input, mat.cols, mat.exl3_suh,
                ws.exl3_act_codes, ws.exl3_act_scales,
                rows, k, k, scale_stride_bytes, stream);
            if (err != hipSuccess) return err;
            return kernel::launch_exl3_mul24_prefill_8a8_rb32_gemmd(
                ws.exl3_act_codes, ws.exl3_act_scales, k, scale_stride_bytes,
                mat.exl3_trellis,
                mat.exl3_row_blocks != nullptr ? 0u : mat.exl3_ka,
                ws.exl3_dense, ws.exl3_ctl, mat.exl3_svh,
                output, mat.rows, rows, n, k, stream, false,
                mat.exl3_row_blocks != nullptr ? false : mat.exl3_half,
                mat.exl3_row_blocks, nullptr);
        }

        hipError_t err = kernel::launch_exl3_mul24_rotate_quantize(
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
    hipStream_t stream,
    void* scratch,
    std::size_t scratch_bytes) {
    if (rows == 0u || local_vocab == 0u) return hipSuccess;
    if (scratch != nullptr && (reinterpret_cast<std::uintptr_t>(scratch) & 3u) == 0u && local_vocab >= 8192u) {
        std::uint32_t chunks = 64u;
        if (rows > 16u) chunks = 8u;
        else if (rows > 8u) chunks = 16u;
        else if (rows > 4u) chunks = 32u;
        const std::size_t need_bytes = static_cast<std::size_t>(rows) * chunks * (2u * sizeof(std::uint32_t));
        if (scratch_bytes >= need_bytes) {
            float* p_vals = static_cast<float*>(scratch);
            std::int32_t* p_ids = reinterpret_cast<std::int32_t*>(
                p_vals + static_cast<std::size_t>(rows) * chunks);
            hipLaunchKernelGGL(
                mistral5_argmax_f32_stage1_kernel,
                dim3(chunks, rows), dim3(256u), 0u, stream,
                logits, p_vals, p_ids, local_vocab, vocab_offset, chunks);
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;
            hipLaunchKernelGGL(
                mistral5_argmax_f32_stage2_kernel,
                dim3(rows), dim3(64u), 0u, stream,
                p_vals, p_ids, out_vals, out_ids, chunks);
            return hipGetLastError();
        }
    }
    hipLaunchKernelGGL(
        mistral5_argmax_f32_kernel, dim3(rows), dim3(256u), 0u, stream,
        logits, out_vals, out_ids, local_vocab, vocab_offset);
    return hipGetLastError();
}

hipError_t launch_row_max_first_validate_f32(
    const float* logits,
    RowMaxFirstStatus* out_rows,
    std::uint32_t rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    hipStream_t stream,
    void* scratch,
    std::size_t scratch_bytes) {
    if (rows == 0u || local_vocab == 0u) return hipSuccess;
    if (logits == nullptr || out_rows == nullptr ||
        vocab_offset > 0x7fffffffu || local_vocab > 0x80000000u - vocab_offset) {
        return hipErrorInvalidValue;
    }
    if (scratch != nullptr && (reinterpret_cast<std::uintptr_t>(scratch) & 3u) == 0u && local_vocab >= 4096u) {
        std::uint32_t chunks = 64u;
        if (rows > 16u) chunks = 8u;
        else if (rows > 8u) chunks = 16u;
        else if (rows > 4u) chunks = 32u;
        const std::size_t count = static_cast<std::size_t>(rows) * chunks;
        const std::size_t need_bytes = count * (3u * sizeof(std::uint32_t));
        if (scratch_bytes >= need_bytes) {
            float* p_max = static_cast<float*>(scratch);
            std::int32_t* p_id = reinterpret_cast<std::int32_t*>(p_max + count);
            std::int32_t* p_st = p_id + count;
            hipLaunchKernelGGL(
                mistral5_row_max_first_validate_f32_stage1_kernel,
                dim3(chunks, rows), dim3(256u), 0u, stream,
                logits, p_max, p_id, p_st, local_vocab, vocab_offset, chunks);
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;
            hipLaunchKernelGGL(
                mistral5_row_max_first_validate_f32_stage2_kernel,
                dim3(rows), dim3(64u), 0u, stream,
                p_max, p_id, p_st, out_rows, chunks);
            return hipGetLastError();
        }
    }
    hipLaunchKernelGGL(
        mistral5_row_max_first_validate_f32_kernel, dim3(rows), dim3(256u), 0u, stream,
        logits, out_rows, local_vocab, vocab_offset);
    return hipGetLastError();
}

hipError_t launch_top_p_collect_f32(
    const float* logits,
    TopPRowCollectOut* out_rows,
    std::uint32_t rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    const TopPCollectBatchParams& params,
    hipStream_t stream,
    void* scratch,
    std::size_t scratch_bytes) {
    if (rows == 0u || local_vocab == 0u) return hipSuccess;
    if (rows > kMistral5GpuGumbelMaxRows || logits == nullptr || out_rows == nullptr ||
        scratch == nullptr || (reinterpret_cast<std::uintptr_t>(scratch) & 7u) != 0u ||
        vocab_offset > 0x7fffffffu || local_vocab > 0x80000000u - vocab_offset) {
        return hipErrorInvalidValue;
    }
    std::uint32_t chunks = 1u;
    if (local_vocab >= 4096u) {
        chunks = 64u;
        if (rows > 16u) chunks = 8u;
        else if (rows > 8u) chunks = 16u;
        else if (rows > 4u) chunks = 32u;
    }
    const std::size_t count = static_cast<std::size_t>(rows) * chunks;
    const std::size_t need_bytes =
        count * (2u * sizeof(double) + sizeof(std::uint32_t)) + rows * sizeof(std::uint32_t);
    if (scratch_bytes < need_bytes) return hipErrorInvalidValue;

    double* p_z = static_cast<double*>(scratch);
    double* p_cm = p_z + count;
    std::uint32_t* p_fin = reinterpret_cast<std::uint32_t*>(p_cm + count);
    std::uint32_t* counters = p_fin + count;

    const hipError_t clr = hipMemsetAsync(counters, 0, rows * sizeof(std::uint32_t), stream);
    if (clr != hipSuccess) return clr;
    hipLaunchKernelGGL(
        mistral5_top_p_collect_f32_stage1_kernel,
        dim3(chunks, rows), dim3(256u), 0u, stream,
        logits, out_rows, p_z, p_cm, p_fin, counters,
        local_vocab, vocab_offset, chunks, params);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    hipLaunchKernelGGL(
        mistral5_top_p_collect_f32_stage2_kernel,
        dim3(rows), dim3(64u), 0u, stream,
        p_z, p_cm, p_fin, counters, out_rows, chunks);
    return hipGetLastError();
}

hipError_t launch_top_p_radix_val_hist_f32(
    const float* logits,
    TopPRadixValHist* out_hists,
    std::uint32_t active_rows,
    std::uint32_t local_vocab,
    const TopPRadixValBatchParams& params,
    hipStream_t stream,
    void* scratch,
    std::size_t scratch_bytes) {
    if (active_rows == 0u || local_vocab == 0u) return hipSuccess;
    if (active_rows > kMistral5GpuGumbelMaxRows || params.pass >= 8u ||
        logits == nullptr || out_hists == nullptr ||
        scratch == nullptr || (reinterpret_cast<std::uintptr_t>(scratch) & 7u) != 0u) {
        return hipErrorInvalidValue;
    }
    std::uint32_t chunks = 1u;
    if (local_vocab >= 4096u) {
        chunks = 64u;
        if (active_rows > 16u) chunks = 8u;
        else if (active_rows > 8u) chunks = 16u;
        else if (active_rows > 4u) chunks = 32u;
    }
    const std::size_t elems = static_cast<std::size_t>(active_rows) * chunks * 16u;
    const std::size_t need_bytes = elems * (sizeof(double) + 3u * sizeof(std::uint32_t));
    if (scratch_bytes < need_bytes) return hipErrorInvalidValue;

    double* p_mass = static_cast<double*>(scratch);
    std::uint32_t* p_cnt = reinterpret_cast<std::uint32_t*>(p_mass + elems);
    std::uint32_t* p_min = p_cnt + elems;
    std::uint32_t* p_max = p_min + elems;

    hipLaunchKernelGGL(
        mistral5_top_p_radix_val_hist_f32_stage1_kernel,
        dim3(chunks, active_rows), dim3(128u), 0u, stream,
        logits, p_mass, p_cnt, p_min, p_max, local_vocab, chunks, params);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    hipLaunchKernelGGL(
        mistral5_top_p_radix_val_hist_f32_stage2_kernel,
        dim3(active_rows), dim3(64u), 0u, stream,
        p_mass, p_cnt, p_min, p_max, out_hists, chunks);
    return hipGetLastError();
}

hipError_t launch_top_p_radix_id_hist_f32(
    const float* logits,
    std::uint32_t* out_counts_256,
    std::uint32_t active_rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    const TopPRadixIdBatchParams& params,
    hipStream_t stream,
    void* scratch,
    std::size_t scratch_bytes) {
    if (active_rows == 0u || local_vocab == 0u) return hipSuccess;
    if (active_rows > kMistral5GpuGumbelMaxRows || params.pass >= 4u ||
        logits == nullptr || out_counts_256 == nullptr ||
        scratch == nullptr || (reinterpret_cast<std::uintptr_t>(scratch) & 3u) != 0u ||
        vocab_offset > 0x7fffffffu || local_vocab > 0x80000000u - vocab_offset) {
        return hipErrorInvalidValue;
    }
    std::uint32_t chunks = 1u;
    if (local_vocab >= 4096u) {
        chunks = 32u;
        if (active_rows > 16u) chunks = 4u;
        else if (active_rows > 8u) chunks = 8u;
        else if (active_rows > 4u) chunks = 16u;
    }
    const std::size_t need_bytes =
        static_cast<std::size_t>(active_rows) * chunks * 256u * sizeof(std::uint32_t);
    if (scratch_bytes < need_bytes) return hipErrorInvalidValue;

    std::uint32_t* p_cnt = static_cast<std::uint32_t*>(scratch);
    hipLaunchKernelGGL(
        mistral5_top_p_radix_id_hist_f32_stage1_kernel,
        dim3(chunks, active_rows), dim3(256u), 0u, stream,
        logits, p_cnt, local_vocab, vocab_offset, chunks, params);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    hipLaunchKernelGGL(
        mistral5_top_p_radix_id_hist_f32_stage2_kernel,
        dim3(active_rows), dim3(256u), 0u, stream,
        p_cnt, out_counts_256, chunks);
    return hipGetLastError();
}

hipError_t launch_top_p_sample_cutoff_f32(
    const float* logits,
    float* out_vals,
    std::int32_t* out_ids,
    std::uint32_t active_rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    const TopPCutoffSampleBatchParams& params,
    hipStream_t stream,
    void* scratch,
    std::size_t scratch_bytes) {
    if (active_rows == 0u || local_vocab == 0u) return hipSuccess;
    if (active_rows > kMistral5GpuGumbelMaxRows || logits == nullptr ||
        out_vals == nullptr || out_ids == nullptr ||
        scratch == nullptr || (reinterpret_cast<std::uintptr_t>(scratch) & 3u) != 0u ||
        vocab_offset > 0x7fffffffu || local_vocab > 0x80000000u - vocab_offset) {
        return hipErrorInvalidValue;
    }
    std::uint32_t chunks = 1u;
    if (local_vocab >= 4096u) {
        chunks = 64u;
        if (active_rows > 16u) chunks = 8u;
        else if (active_rows > 8u) chunks = 16u;
        else if (active_rows > 4u) chunks = 32u;
    }
    const std::size_t count = static_cast<std::size_t>(active_rows) * chunks;
    const std::size_t need_bytes = count * (sizeof(float) + sizeof(std::int32_t));
    if (scratch_bytes < need_bytes) return hipErrorInvalidValue;

    float* p_vals = static_cast<float*>(scratch);
    std::int32_t* p_ids = reinterpret_cast<std::int32_t*>(p_vals + count);
    hipLaunchKernelGGL(
        mistral5_top_p_sample_cutoff_f32_stage1_kernel,
        dim3(chunks, active_rows), dim3(256u), 0u, stream,
        logits, p_vals, p_ids, local_vocab, vocab_offset, chunks, params);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    hipLaunchKernelGGL(
        mistral5_gumbel_coupled_sample_f32_stage2_kernel,
        dim3(active_rows), dim3(64u), 0u, stream,
        p_vals, p_ids, out_vals, out_ids, chunks);
    return hipGetLastError();
}

hipError_t launch_row_max_validate_f32(
    const float* logits,
    float* out_max,
    std::int32_t* out_status,
    std::uint32_t rows,
    std::uint32_t local_vocab,
    hipStream_t stream,
    void* scratch,
    std::size_t scratch_bytes) {
    if (rows == 0u || local_vocab == 0u) return hipSuccess;
    if (scratch != nullptr && (reinterpret_cast<std::uintptr_t>(scratch) & 3u) == 0u && local_vocab >= 8192u) {
        std::uint32_t chunks = 64u;
        if (rows > 16u) chunks = 8u;
        else if (rows > 8u) chunks = 16u;
        else if (rows > 4u) chunks = 32u;
        const std::size_t need_bytes = static_cast<std::size_t>(rows) * chunks * (2u * sizeof(std::uint32_t));
        if (scratch_bytes >= need_bytes) {
            float* p_max = static_cast<float*>(scratch);
            std::int32_t* p_st = reinterpret_cast<std::int32_t*>(
                p_max + static_cast<std::size_t>(rows) * chunks);
            hipLaunchKernelGGL(
                mistral5_row_max_validate_f32_stage1_kernel,
                dim3(chunks, rows), dim3(256u), 0u, stream,
                logits, p_max, p_st, local_vocab, chunks);
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;
            hipLaunchKernelGGL(
                mistral5_row_max_validate_f32_stage2_kernel,
                dim3(rows), dim3(64u), 0u, stream,
                p_max, p_st, out_max, out_status, chunks);
            return hipGetLastError();
        }
    }
    hipLaunchKernelGGL(
        mistral5_row_max_validate_f32_kernel, dim3(rows), dim3(256u), 0u, stream,
        logits, out_max, out_status, local_vocab);
    return hipGetLastError();
}

hipError_t launch_gumbel_coupled_sample_f32(
    const float* logits,
    float* out_vals,
    std::int32_t* out_ids,
    std::uint32_t rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    const GumbelCoupledBatchParams& params,
    hipStream_t stream,
    void* scratch,
    std::size_t scratch_bytes) {
    if (rows == 0u || local_vocab == 0u) return hipSuccess;
    if (rows > kMistral5GpuGumbelMaxRows || vocab_offset > 0x7fffffffu ||
        local_vocab > 0x80000000u - vocab_offset) return hipErrorInvalidValue;
    if (scratch != nullptr && (reinterpret_cast<std::uintptr_t>(scratch) & 3u) == 0u && local_vocab >= 8192u) {
        std::uint32_t chunks = 64u;
        if (rows > 16u) chunks = 8u;
        else if (rows > 8u) chunks = 16u;
        else if (rows > 4u) chunks = 32u;
        const std::size_t need_bytes = static_cast<std::size_t>(rows) * chunks * (2u * sizeof(std::uint32_t));
        if (scratch_bytes >= need_bytes) {
            float* p_vals = static_cast<float*>(scratch);
            std::int32_t* p_ids = reinterpret_cast<std::int32_t*>(
                p_vals + static_cast<std::size_t>(rows) * chunks);
            hipLaunchKernelGGL(
                mistral5_gumbel_coupled_sample_f32_stage1_kernel,
                dim3(chunks, rows), dim3(256u), 0u, stream,
                logits, p_vals, p_ids, local_vocab, vocab_offset, chunks, params);
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;
            hipLaunchKernelGGL(
                mistral5_gumbel_coupled_sample_f32_stage2_kernel,
                dim3(rows), dim3(64u), 0u, stream,
                p_vals, p_ids, out_vals, out_ids, chunks);
            return hipGetLastError();
        }
    }
    hipLaunchKernelGGL(
        mistral5_gumbel_coupled_sample_f32_kernel, dim3(rows), dim3(256u), 0u, stream,
        logits, out_vals, out_ids, local_vocab, vocab_offset, params);
    return hipGetLastError();
}

hipError_t launch_top_p_sample_f32(
    const float* logits,
    float* out_vals,
    std::int32_t* out_ids,
    std::uint32_t rows,
    std::uint32_t vocab_size,
    const TopPSamplingBatchParams& params,
    hipStream_t stream) {
    if (rows == 0u || vocab_size == 0u) return hipSuccess;
    if (rows > kMistral5GpuGumbelMaxRows || vocab_size > 0x7fffffffu ||
        logits == nullptr || out_vals == nullptr || out_ids == nullptr) {
        return hipErrorInvalidValue;
    }
    for (std::uint32_t r = 0; r < rows; ++r) {
        if (!std::isfinite(params.lmax[r]) || params.first_id[r] < 0 ||
            static_cast<std::uint32_t>(params.first_id[r]) >= vocab_size ||
            !std::isfinite(params.temperature[r]) || !(params.temperature[r] > 0.0f) ||
            !(params.top_p[r] > 0.0f && params.top_p[r] < 1.0f) ||
            !(params.min_p[r] >= 0.0f && params.min_p[r] <= 1.0f)) return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(
        mistral5_top_p_sample_f32_kernel, dim3(rows), dim3(128u), 0u, stream,
        logits, out_vals, out_ids, vocab_size, params);
    return hipGetLastError();
}

hipError_t launch_exl3_fused_decode_group(
    const Exl3FusedGroupItem* items,
    std::uint32_t num_items,
    const bf16_t* input,
    std::uint32_t rows,
    bool apply_clamped_sqrelu,
    float clamp_scale,
    hipStream_t stream,
    float* splitk_yprime,
    std::uint32_t* splitk_ctl,
    std::size_t splitk_yprime_floats,
    std::uint32_t splitk_ctl_words,
    std::int8_t* act_codes,
    float* act_scales,
    std::size_t act_codes_cap,
    std::size_t act_scales_cap) {
    if (rows == 0u || num_items == 0u) return hipSuccess;
    if (rows > 32u || num_items > 4u || items == nullptr || input == nullptr ||
        (reinterpret_cast<std::uintptr_t>(input) & 7u) != 0u) {
        return hipErrorNotSupported;
    }
    Exl3GroupDesc desc{};
    desc.num_items = num_items;
    std::uint32_t k = 0u;
    std::uint32_t total_nb = 0u;
    bool all_rate12 = true;
    for (std::uint32_t i = 0u; i < num_items; ++i) {
        const DeviceMatrix* m = items[i].mat;
        if (m == nullptr || items[i].out == nullptr ||
            m->format != MatrixStorageFormat::Exl3Int8 ||
            !m->exl3_suh || !m->exl3_svh || !m->exl3_trellis ||
            !m->cols || !m->rows || m->exl3_ka > 8u ||
            !quantization::exl3::exl3_valid_rate_x2(2u * m->exl3_ka + (m->exl3_half ? 1u : 0u)) ||
            m->exl3_row_blocks != nullptr ||
            m->exl3_padded_cols != m->cols || m->exl3_padded_rows != m->rows ||
            (m->cols % 128u) != 0u || (m->rows % 128u) != 0u ||
            m->cols > 8192u ||
            (reinterpret_cast<std::uintptr_t>(m->exl3_suh) & 7u) != 0u ||
            (reinterpret_cast<std::uintptr_t>(m->exl3_svh) & 7u) != 0u ||
            (reinterpret_cast<std::uintptr_t>(m->exl3_trellis) & 3u) != 0u) {
            return hipErrorNotSupported;
        }
        if (rows > 4u && (reinterpret_cast<std::uintptr_t>(items[i].out) & 7u) != 0u) {
            return hipErrorNotSupported;
        }
        if (i == 0u) {
            k = m->cols;
        } else if (m->cols != k) {
            return hipErrorNotSupported;
        }
        const std::uint32_t rx2 = 2u * m->exl3_ka + (m->exl3_half ? 1u : 0u);
        if (rx2 != 12u) all_rate12 = false;
        desc.trellis[i] = reinterpret_cast<const std::uint32_t*>(m->exl3_trellis);
        desc.suh[i] = m->exl3_suh;
        desc.svh[i] = m->exl3_svh;
        desc.out[i] = items[i].out;
        desc.n_cols[i] = m->rows;
        desc.rate_x2[i] = rx2;
        total_nb += (m->rows >> 7u);
        desc.nb_end[i] = total_nb;
    }
    const float inv_clamp = clamp_scale != 0.0f ? (1.0f / clamp_scale) : 0.0f;
    const std::uint32_t groups = k >> 7u;

    if (rows > 4u) {
        const std::size_t need_codes = static_cast<std::size_t>(num_items) * rows * k;
        const std::size_t need_scales = static_cast<std::size_t>(num_items) * rows * groups;
        if (act_codes == nullptr || act_scales == nullptr ||
            (reinterpret_cast<std::uintptr_t>(act_codes) & 15u) != 0u ||
            need_codes > act_codes_cap || need_scales > act_scales_cap) {
            return hipErrorNotSupported;
        }
        std::uint32_t split_k = 1u;
        for (std::uint32_t i = 0u; i < num_items; ++i) {
            const auto n = desc.n_cols[i];
            const auto scratch_rows = static_cast<std::uint32_t>(splitk_yprime_floats / n);
            const auto wanted = kernel::exl3_mul24_gemm_splits(rows, n, k, scratch_rows, items[i].mat->exl3_ka);
            const auto width = (groups + wanted - 1u) / wanted;
            desc.item_splits[i] = (groups + width - 1u) / width;
            split_k = std::max(split_k, desc.item_splits[i]);
        }
        if (split_k > 1u && (splitk_yprime == nullptr || splitk_ctl == nullptr ||
            (reinterpret_cast<std::uintptr_t>(splitk_yprime) & 15u) != 0u ||
            total_nb > splitk_ctl_words ||
            static_cast<std::size_t>(total_nb) * split_k * rows * 128u > splitk_yprime_floats)) {
            return hipErrorNotSupported;
        }
        hipLaunchKernelGGL(
            mistral5_exl3_group_rotate_quantize_kernel,
            dim3(rows, num_items), dim3(256u), 0u, stream,
            desc, input, act_codes, act_scales, rows, k);
        const hipError_t rerr = hipGetLastError();
        if (rerr != hipSuccess) return rerr;

        auto dispatch_wmma = [&](auto mt_tag, auto f_tag, auto a_tag, auto sk_tag) -> hipError_t {
            constexpr std::uint32_t kMT = decltype(mt_tag)::value;
            constexpr bool kF12 = decltype(f_tag)::value;
            constexpr bool kAct = decltype(a_tag)::value;
            constexpr bool kSk = decltype(sk_tag)::value;
            const dim3 grid = kSk ? dim3(total_nb, split_k) : dim3(total_nb);
            hipLaunchKernelGGL(
                (mistral5_exl3_nmajor_wmma_group_kernel<kMT, kF12, kAct, kSk>),
                grid, dim3(256u), 0u, stream,
                desc, act_codes, act_scales, rows, k, split_k,
                splitk_yprime, splitk_ctl, clamp_scale, inv_clamp);
            return hipGetLastError();
        };
        auto dispatch_sk = [&](auto mt_tag, auto f_tag, auto a_tag) -> hipError_t {
            return split_k > 1u
                ? dispatch_wmma(mt_tag, f_tag, a_tag, std::true_type{})
                : dispatch_wmma(mt_tag, f_tag, a_tag, std::false_type{});
        };
        auto dispatch_act = [&](auto mt_tag, auto f_tag) -> hipError_t {
            return apply_clamped_sqrelu
                ? dispatch_sk(mt_tag, f_tag, std::true_type{})
                : dispatch_sk(mt_tag, f_tag, std::false_type{});
        };
        auto dispatch_rate = [&](auto mt_tag) -> hipError_t {
            return all_rate12
                ? dispatch_act(mt_tag, std::true_type{})
                : dispatch_act(mt_tag, std::false_type{});
        };
        if (rows <= 16u) return dispatch_rate(std::integral_constant<std::uint32_t, 1u>{});
        return dispatch_rate(std::integral_constant<std::uint32_t, 2u>{});
    }
    std::uint32_t split_k = 1u;
    if (splitk_yprime != nullptr && splitk_ctl != nullptr &&
        (reinterpret_cast<std::uintptr_t>(splitk_yprime) & 15u) == 0u &&
        total_nb <= splitk_ctl_words) {
        std::uint32_t cand = 1u;
        if ((total_nb <= 24u && groups >= 4u) || (rows == 1u && total_nb <= 32u && groups >= 16u)) {
            cand = 4u;
        } else if (total_nb <= 32u && groups >= 4u) {
            cand = 2u;
        } else if (total_nb <= 80u && groups >= 8u) {
            cand = 2u;
        }
        if (cand > 1u &&
            static_cast<std::size_t>(total_nb) * cand * rows * 128u <= splitk_yprime_floats) {
            const std::uint32_t max_sg = (groups + cand - 1u) / cand;
            const std::size_t sk_smem =
                static_cast<std::size_t>(rows) * max_sg * (128u + sizeof(float));
            if (sk_smem <= 56u * 1024u) {
                split_k = cand;
            }
        }
    }

    if (split_k > 1u) {
        const std::uint32_t max_sg = (groups + split_k - 1u) / split_k;
        const std::size_t sk_smem =
            static_cast<std::size_t>(rows) * max_sg * (128u + sizeof(float));
        auto dispatch_sk = [&](auto r_tag, auto f_tag, auto a_tag) -> hipError_t {
            hipLaunchKernelGGL(
                (mistral5_exl3_nmajor_fused_decode_splitk_kernel<
                    decltype(r_tag)::value, decltype(f_tag)::value, decltype(a_tag)::value>),
                dim3(total_nb, split_k), dim3(256u), sk_smem, stream,
                desc, input, k, split_k, max_sg, splitk_yprime, splitk_ctl, clamp_scale, inv_clamp);
            return hipGetLastError();
        };
        auto dispatch_sk_act = [&](auto r_tag, auto f_tag) -> hipError_t {
            return apply_clamped_sqrelu
                ? dispatch_sk(r_tag, f_tag, std::true_type{})
                : dispatch_sk(r_tag, f_tag, std::false_type{});
        };
        auto dispatch_sk_rate = [&](auto r_tag) -> hipError_t {
            return all_rate12
                ? dispatch_sk_act(r_tag, std::true_type{})
                : dispatch_sk_act(r_tag, std::false_type{});
        };
        switch (rows) {
            case 1u: return dispatch_sk_rate(std::integral_constant<std::uint32_t, 1u>{});
            case 2u: return dispatch_sk_rate(std::integral_constant<std::uint32_t, 2u>{});
            case 3u: return dispatch_sk_rate(std::integral_constant<std::uint32_t, 3u>{});
            default: return dispatch_sk_rate(std::integral_constant<std::uint32_t, 4u>{});
        }
    }

    const std::size_t smem_bytes =
        static_cast<std::size_t>(rows) * (k + (k >> 7u) * sizeof(float) + 128u * sizeof(float));
    if (smem_bytes > 56u * 1024u) {
        return hipErrorNotSupported;
    }

    auto dispatch = [&](auto r_tag, auto f_tag, auto a_tag) -> hipError_t {
        hipLaunchKernelGGL(
            (mistral5_exl3_nmajor_fused_decode_kernel<
                decltype(r_tag)::value, decltype(f_tag)::value, decltype(a_tag)::value>),
            dim3(total_nb), dim3(256u), smem_bytes, stream,
            desc, input, k, clamp_scale, inv_clamp);
        return hipGetLastError();
    };
    auto dispatch_act = [&](auto r_tag, auto f_tag) -> hipError_t {
        return apply_clamped_sqrelu
            ? dispatch(r_tag, f_tag, std::true_type{})
            : dispatch(r_tag, f_tag, std::false_type{});
    };
    auto dispatch_rate = [&](auto r_tag) -> hipError_t {
        return all_rate12
            ? dispatch_act(r_tag, std::true_type{})
            : dispatch_act(r_tag, std::false_type{});
    };
    switch (rows) {
        case 1u: return dispatch_rate(std::integral_constant<std::uint32_t, 1u>{});
        case 2u: return dispatch_rate(std::integral_constant<std::uint32_t, 2u>{});
        case 3u: return dispatch_rate(std::integral_constant<std::uint32_t, 3u>{});
        default: return dispatch_rate(std::integral_constant<std::uint32_t, 4u>{});
    }
}

hipError_t launch_bf16_dual_small_linear(
    const bf16_t* w0,
    std::uint32_t n0,
    bf16_t* out0,
    const bf16_t* w1,
    std::uint32_t n1,
    bf16_t* out1,
    const bf16_t* input,
    std::uint32_t rows,
    std::uint32_t in_features,
    hipStream_t stream) {
    if (rows == 0u || (n0 + n1) == 0u || in_features == 0u) return hipSuccess;
    if (rows > 4u || (in_features % 8u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(w0) & 15u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(w1) & 15u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(input) & 15u) != 0u) {
        return hipErrorNotSupported;
    }
    const dim3 grid((n0 + n1 + 7u) / 8u);
    auto go = [&](auto r_tag) -> hipError_t {
        hipLaunchKernelGGL(
            (mistral5_bf16_dual_small_linear_kernel<decltype(r_tag)::value>),
            grid, dim3(256u), 0u, stream,
            w0, n0, out0, w1, n1, out1, input, in_features);
        return hipGetLastError();
    };
    switch (rows) {
        case 1u: return go(std::integral_constant<std::uint32_t, 1u>{});
        case 2u: return go(std::integral_constant<std::uint32_t, 2u>{});
        case 3u: return go(std::integral_constant<std::uint32_t, 3u>{});
        default: return go(std::integral_constant<std::uint32_t, 4u>{});
    }
}

hipError_t launch_bf16_dual_mixed_linear(
    const bf16_t* w0,
    std::uint32_t n0,
    float* out0_f32,
    const bf16_t* w1,
    std::uint32_t n1,
    bf16_t* out1_bf16,
    const bf16_t* input,
    std::uint32_t rows,
    std::uint32_t in_features,
    hipStream_t stream) {
    if (rows == 0u || (n0 == 0u && n1 == 0u) || in_features == 0u) return hipSuccess;
    if (n0 > UINT32_MAX - n1 || rows > 4u) return hipErrorNotSupported;
    const std::size_t smem_bytes = static_cast<std::size_t>(rows) * in_features * sizeof(bf16_t);
    if ((in_features % 8u) != 0u || smem_bytes > 32u * 1024u ||
        input == nullptr || (reinterpret_cast<std::uintptr_t>(input) & 15u) != 0u ||
        (n0 > 0u && (w0 == nullptr || out0_f32 == nullptr || (reinterpret_cast<std::uintptr_t>(w0) & 15u) != 0u)) ||
        (n1 > 0u && (w1 == nullptr || out1_bf16 == nullptr || (reinterpret_cast<std::uintptr_t>(w1) & 15u) != 0u))) {
        return hipErrorNotSupported;
    }
    const dim3 grid((n0 + n1 - 1u) / 8u + 1u);
    auto go = [&](auto r_tag) -> hipError_t {
        hipLaunchKernelGGL(
            (mistral5_bf16_dual_mixed_linear_kernel<decltype(r_tag)::value>),
            grid, dim3(256u), smem_bytes, stream,
            w0, n0, out0_f32, w1, n1, out1_bf16, input, in_features);
        return hipGetLastError();
    };
    switch (rows) {
        case 1u: return go(std::integral_constant<std::uint32_t, 1u>{});
        case 2u: return go(std::integral_constant<std::uint32_t, 2u>{});
        case 3u: return go(std::integral_constant<std::uint32_t, 3u>{});
        default: return go(std::integral_constant<std::uint32_t, 4u>{});
    }
}

hipError_t launch_lm_head_fused_top2(
    const DeviceMatrix& output_weight,
    const bf16_t* hidden,
    float* scratch_f32,
    std::size_t scratch_floats,
    float* out_vals,
    std::int32_t* out_ids,
    std::uint32_t rows,
    std::uint32_t vocab_offset,
    bool top2_mode,
    hipStream_t stream) {
    if (rows == 0u || output_weight.rows == 0u) return hipSuccess;
    const bool is_int8 = output_weight.format == MatrixStorageFormat::Int8W32;
    const bool is_bf16 = output_weight.format == MatrixStorageFormat::Bf16;
    if (hidden == nullptr || out_vals == nullptr || out_ids == nullptr ||
        output_weight.cols == 0u || vocab_offset > 0x7fffffffu ||
        output_weight.rows > 0x80000000u - vocab_offset ||
        (is_int8 && (!output_weight.int8_codes || !output_weight.int8_scales)) ||
        (is_bf16 && !output_weight.data)) return hipErrorInvalidValue;
    if ((!is_int8 && !is_bf16) || rows > kMistral5MaxBatchRows ||
        (is_int8 && (reinterpret_cast<std::uintptr_t>(output_weight.int8_codes) & 15u) != 0u) ||
        (is_bf16 && (reinterpret_cast<std::uintptr_t>(output_weight.data) & 3u) != 0u) ||
        (reinterpret_cast<std::uintptr_t>(hidden) & 15u) != 0u) {
        return hipErrorNotSupported;
    }

    if (rows >= 5u) {
        const bool kc256 = (rows <= 32u) && ((output_weight.cols % 256u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(output_weight.int8_scales) & 15u) == 0u);
        if (!is_int8 || (output_weight.cols % 128u) != 0u ||
            (reinterpret_cast<std::uintptr_t>(output_weight.int8_scales) & 7u) != 0u) {
            return hipErrorNotSupported;
        }
        constexpr std::uint32_t kTileN = 128u;
        const std::uint32_t max_blocks = std::min(kLmHeadPersistBlocks, (output_weight.rows + kTileN - 1u) / kTileN);
        const std::uint32_t num_blocks = std::max(1u, max_blocks);
        const std::size_t need_floats = static_cast<std::size_t>(rows) * num_blocks * 4u;
        if (scratch_f32 == nullptr || scratch_floats < need_floats) {
            return hipErrorNotSupported;
        }
        float* p_vals = scratch_f32;
        std::int32_t* p_ids = reinterpret_cast<std::int32_t*>(
            scratch_f32 + static_cast<std::size_t>(rows) * num_blocks * 2u);
        const auto* codes = reinterpret_cast<const std::uint8_t*>(output_weight.int8_codes);
        if (rows <= 16u) {
            if (kc256) {
                hipLaunchKernelGGL(
                    (mistral5_lm_head_int8_w32_wmma_fused_top2_stage1_kernel<1u, 256u>),
                    dim3(num_blocks), dim3(256u), 0u, stream,
                    hidden, codes, output_weight.int8_scales, p_vals, p_ids,
                    rows, output_weight.rows, vocab_offset, output_weight.cols);
            } else {
                hipLaunchKernelGGL(
                    (mistral5_lm_head_int8_w32_wmma_fused_top2_stage1_kernel<1u, 128u>),
                    dim3(num_blocks), dim3(256u), 0u, stream,
                    hidden, codes, output_weight.int8_scales, p_vals, p_ids,
                    rows, output_weight.rows, vocab_offset, output_weight.cols);
            }
        } else if (rows <= 32u) {
            if (kc256) {
                hipLaunchKernelGGL(
                    (mistral5_lm_head_int8_w32_wmma_fused_top2_stage1_kernel<2u, 256u>),
                    dim3(num_blocks), dim3(256u), 0u, stream,
                    hidden, codes, output_weight.int8_scales, p_vals, p_ids,
                    rows, output_weight.rows, vocab_offset, output_weight.cols);
            } else {
                hipLaunchKernelGGL(
                    (mistral5_lm_head_int8_w32_wmma_fused_top2_stage1_kernel<2u, 128u>),
                    dim3(num_blocks), dim3(256u), 0u, stream,
                    hidden, codes, output_weight.int8_scales, p_vals, p_ids,
                    rows, output_weight.rows, vocab_offset, output_weight.cols);
            }
        } else if (rows <= 48u) {
            hipLaunchKernelGGL(
                (mistral5_lm_head_int8_w32_wmma_fused_top2_stage1_kernel<3u, 128u>),
                dim3(num_blocks), dim3(256u), 0u, stream,
                hidden, codes, output_weight.int8_scales, p_vals, p_ids,
                rows, output_weight.rows, vocab_offset, output_weight.cols);
        } else {
            hipLaunchKernelGGL(
                (mistral5_lm_head_int8_w32_wmma_fused_top2_stage1_kernel<4u, 128u>),
                dim3(num_blocks), dim3(256u), 0u, stream,
                hidden, codes, output_weight.int8_scales, p_vals, p_ids,
                rows, output_weight.rows, vocab_offset, output_weight.cols);
        }
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
        hipLaunchKernelGGL(
            mistral5_lm_head_fused_top2_stage2_kernel,
            dim3(rows), dim3(256u), 0u, stream,
            p_vals, p_ids, out_vals, out_ids, num_blocks, top2_mode ? 1u : 0u);
        return hipGetLastError();
    }

    if ((output_weight.cols % 128u) != 0u) {
        return hipErrorNotSupported;
    }
    const std::size_t smem_bytes = static_cast<std::size_t>(rows) * output_weight.cols * sizeof(bf16_t);
    if (smem_bytes > 56u * 1024u) {
        return hipErrorNotSupported;
    }
    const std::uint32_t max_blocks = std::min(kLmHeadPersistBlocks, (output_weight.rows + 7u) / 8u);
    const std::uint32_t num_blocks = std::max(1u, max_blocks);
    const std::size_t need_floats = static_cast<std::size_t>(rows) * num_blocks * 4u;
    if (scratch_f32 == nullptr || scratch_floats < need_floats) {
        return hipErrorNotSupported;
    }

    float* p_vals = scratch_f32;
    std::int32_t* p_ids = reinterpret_cast<std::int32_t*>(
        scratch_f32 + static_cast<std::size_t>(rows) * num_blocks * 2u);

    auto launch_s1 = [&](auto r_tag, auto i8_tag) -> hipError_t {
        hipLaunchKernelGGL(
            (mistral5_lm_head_fused_top2_stage1_kernel<decltype(r_tag)::value, decltype(i8_tag)::value>),
            dim3(num_blocks), dim3(256u), smem_bytes, stream,
            hidden,
            is_int8 ? reinterpret_cast<const std::uint8_t*>(output_weight.int8_codes) : nullptr,
            is_int8 ? output_weight.int8_scales : nullptr,
            is_bf16 ? static_cast<const bf16_t*>(output_weight.data) : nullptr,
            p_vals, p_ids, output_weight.rows, vocab_offset, output_weight.cols);
        return hipGetLastError();
    };
    auto dispatch_fmt = [&](auto r_tag) -> hipError_t {
        return is_int8
            ? launch_s1(r_tag, std::true_type{})
            : launch_s1(r_tag, std::false_type{});
    };
    hipError_t err = hipSuccess;
    switch (rows) {
        case 1u: err = dispatch_fmt(std::integral_constant<std::uint32_t, 1u>{}); break;
        case 2u: err = dispatch_fmt(std::integral_constant<std::uint32_t, 2u>{}); break;
        case 3u: err = dispatch_fmt(std::integral_constant<std::uint32_t, 3u>{}); break;
        default: err = dispatch_fmt(std::integral_constant<std::uint32_t, 4u>{}); break;
    }
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL(
        mistral5_lm_head_fused_top2_stage2_kernel,
        dim3(rows), dim3(256u), 0u, stream,
        p_vals, p_ids, out_vals, out_ids, num_blocks, top2_mode ? 1u : 0u);
    return hipGetLastError();
}

}
