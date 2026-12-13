#include <shelf/models/qwen4/clef/clef_head_kernels.h>
#include <shelf/models/qwen4/clef/clef_head_config.h>

#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace shelf::qwen4::clef {
namespace {

__device__ __forceinline__ float bf16_to_f32_dev(bf16_t v) {
    return __uint_as_float(static_cast<unsigned int>(v.data) << 16u);
}

__device__ __forceinline__ bf16_t f32_to_bf16_dev(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return bf16_t{0x7FC0u};
        return bf16_t{static_cast<std::uint16_t>(u >> 16u)};
    }
    const unsigned int bias = 0x7FFFu + ((u >> 16u) & 1u);
    u += bias;
    return bf16_t{static_cast<std::uint16_t>(u >> 16u)};
}

__device__ __forceinline__ float warp_reduce_sum_32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem) {
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5u;
    v = warp_reduce_sum_32(v);
    if (lane == 0u) smem[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0u) {
        float wv = lane < 8u ? smem[lane] : 0.0f;
        wv = warp_reduce_sum_32(wv);
        if (lane == 0u) smem[0] = wv;
    }
    __syncthreads();
    out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float gelu_exact_dev(float x) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

__global__ __launch_bounds__(256) void clef_layernorm_bf16_kernel(
    const bf16_t* __restrict__ input,
    const bf16_t* __restrict__ weight,
    const bf16_t* __restrict__ bias,
    bf16_t* __restrict__ output,
    std::uint32_t dim,
    float eps) {
    __shared__ float smem[8];
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const bf16_t* x = input + static_cast<std::size_t>(row) * dim;
    bf16_t* y = output + static_cast<std::size_t>(row) * dim;

    float sum = 0.0f;
    for (std::uint32_t c = tid; c < dim; c += 256u) {
        sum += bf16_to_f32_dev(x[c]);
    }
    const float mean = block_reduce_sum_256(sum, smem) / static_cast<float>(dim);

    float var_sum = 0.0f;
    for (std::uint32_t c = tid; c < dim; c += 256u) {
        const float d = bf16_to_f32_dev(x[c]) - mean;
        var_sum += d * d;
    }
    const float inv_std =
        rsqrtf(block_reduce_sum_256(var_sum, smem) / static_cast<float>(dim) + eps);

    for (std::uint32_t c = tid; c < dim; c += 256u) {
        const float norm = (bf16_to_f32_dev(x[c]) - mean) * inv_std;
        const float val = norm * bf16_to_f32_dev(weight[c]) + bf16_to_f32_dev(bias[c]);
        y[c] = f32_to_bf16_dev(val);
    }
}

__global__ __launch_bounds__(256) void clef_bias_act_res_bf16_kernel(
    const bf16_t* input,
    const bf16_t* __restrict__ bias,
    const bf16_t* residual,
    bf16_t* output,
    std::uint32_t total,
    std::uint32_t cols,
    std::uint32_t flags) {
    const std::uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;
    float v = bf16_to_f32_dev(input[idx]);
    if (bias != nullptr) v += bf16_to_f32_dev(bias[idx % cols]);
    if ((flags & 1u) != 0u) v = gelu_exact_dev(v);
    if ((flags & 2u) != 0u && residual != nullptr) v += bf16_to_f32_dev(residual[idx]);
    output[idx] = f32_to_bf16_dev(v);
}

__global__ __launch_bounds__(256) void clef_span_mean_bf16_kernel(
    const bf16_t* __restrict__ src,
    const std::uint32_t* __restrict__ span_begins,
    const std::uint32_t* __restrict__ span_ends,
    bf16_t* __restrict__ output,
    std::uint32_t dim) {
    const std::uint32_t s = blockIdx.x;
    const std::uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= dim) return;
    const std::uint32_t begin = span_begins[s];
    const std::uint32_t end = span_ends[s];
    float sum = 0.0f;
    for (std::uint32_t t = begin; t < end; ++t) {
        sum += bf16_to_f32_dev(src[static_cast<std::size_t>(t) * dim + col]);
    }
    const float inv = 1.0f / static_cast<float>(end - begin);
    output[static_cast<std::size_t>(s) * dim + col] = f32_to_bf16_dev(sum * inv);
}

__global__ __launch_bounds__(256) void clef_lex_span_mean_bf16_kernel(
    const bf16_t* __restrict__ lm_head,
    const std::int32_t* __restrict__ lex_ids,
    const std::uint32_t* __restrict__ lex_offsets,
    bf16_t* __restrict__ output,
    std::uint32_t dim) {
    const std::uint32_t opt = blockIdx.x;
    const std::uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= dim) return;
    const std::uint32_t begin = lex_offsets[opt];
    const std::uint32_t end = lex_offsets[opt + 1u];
    float sum = 0.0f;
    for (std::uint32_t p = begin; p < end; ++p) {
        const std::size_t tid = static_cast<std::size_t>(lex_ids[p]);
        sum += bf16_to_f32_dev(lm_head[tid * dim + col]);
    }
    const float inv = 1.0f / static_cast<float>(end - begin);
    output[static_cast<std::size_t>(opt) * dim + col] = f32_to_bf16_dev(sum * inv);
}

__global__ __launch_bounds__(256) void clef_init_option_queries_bf16_kernel(
    const bf16_t* __restrict__ opt_ctx_proj,
    const bf16_t* __restrict__ opt_lex_proj,
    const bf16_t* __restrict__ opt_q_proj,
    const std::uint32_t* __restrict__ opt_to_q,
    bf16_t* __restrict__ output,
    std::uint32_t width) {
    const std::uint32_t opt = blockIdx.x;
    const std::uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= width) return;
    const std::uint32_t qi = opt_to_q[opt];
    const std::size_t o_idx = static_cast<std::size_t>(opt) * width + col;
    const std::size_t q_idx = static_cast<std::size_t>(qi) * width + col;
    const float val = bf16_to_f32_dev(opt_ctx_proj[o_idx]) +
                      bf16_to_f32_dev(opt_lex_proj[o_idx]) +
                      bf16_to_f32_dev(opt_q_proj[q_idx]);
    output[o_idx] = f32_to_bf16_dev(val);
}

__global__ __launch_bounds__(32) void clef_mha_hd64_bf16_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ output,
    std::uint32_t nkv,
    std::uint32_t width) {
    const std::uint32_t qi = blockIdx.x;
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t lane = threadIdx.x;
    const std::size_t q_base = static_cast<std::size_t>(qi) * width + static_cast<std::size_t>(h) * 64u;
    const float q0 = bf16_to_f32_dev(q[q_base + lane]);
    const float q1 = bf16_to_f32_dev(q[q_base + lane + 32u]);

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    constexpr float kScale = 0.125f;

    for (std::uint32_t ki = 0u; ki < nkv; ++ki) {
        const std::size_t kv_base =
            static_cast<std::size_t>(ki) * width + static_cast<std::size_t>(h) * 64u;
        const float k0 = bf16_to_f32_dev(k[kv_base + lane]);
        const float k1 = bf16_to_f32_dev(k[kv_base + lane + 32u]);
        const float score = warp_reduce_sum_32(q0 * k0 + q1 * k1) * kScale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = m_val == -FLT_MAX ? 0.0f : expf(m_val - m_new);
        const float p = expf(score - m_new);
        const float v0 = bf16_to_f32_dev(v[kv_base + lane]);
        const float v1 = bf16_to_f32_dev(v[kv_base + lane + 32u]);
        acc0 = acc0 * alpha + p * v0;
        acc1 = acc1 * alpha + p * v1;
        l_val = l_val * alpha + p;
        m_val = m_new;
    }

    const float inv_l = 1.0f / l_val;
    output[q_base + lane] = f32_to_bf16_dev(acc0 * inv_l);
    output[q_base + lane + 32u] = f32_to_bf16_dev(acc1 * inv_l);
}

__global__ __launch_bounds__(32) void clef_mha_generic_bf16_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ output,
    std::uint32_t nkv,
    std::uint32_t width,
    std::uint32_t head_dim) {
    __shared__ float sq[128];
    __shared__ float sacc[128];
    const std::uint32_t qi = blockIdx.x;
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t lane = threadIdx.x;
    const std::size_t q_base =
        static_cast<std::size_t>(qi) * width + static_cast<std::size_t>(h) * head_dim;

    for (std::uint32_t d = lane; d < head_dim; d += 32u) {
        sq[d] = bf16_to_f32_dev(q[q_base + d]);
        sacc[d] = 0.0f;
    }
    __syncthreads();

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    for (std::uint32_t ki = 0u; ki < nkv; ++ki) {
        const std::size_t kv_base =
            static_cast<std::size_t>(ki) * width + static_cast<std::size_t>(h) * head_dim;
        float partial = 0.0f;
        for (std::uint32_t d = lane; d < head_dim; d += 32u) {
            partial += sq[d] * bf16_to_f32_dev(k[kv_base + d]);
        }
        const float score = warp_reduce_sum_32(partial) * scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = m_val == -FLT_MAX ? 0.0f : expf(m_val - m_new);
        const float p = expf(score - m_new);
        for (std::uint32_t d = lane; d < head_dim; d += 32u) {
            sacc[d] = sacc[d] * alpha + p * bf16_to_f32_dev(v[kv_base + d]);
        }
        l_val = l_val * alpha + p;
        m_val = m_new;
    }

    const float inv_l = 1.0f / l_val;
    for (std::uint32_t d = lane; d < head_dim; d += 32u) {
        output[q_base + d] = f32_to_bf16_dev(sacc[d] * inv_l);
    }
}

__global__ __launch_bounds__(256) void clef_option_summary_pool_bf16_kernel(
    const bf16_t* __restrict__ routed_opts,
    const bf16_t* __restrict__ base_fields,
    const std::uint32_t* __restrict__ opt_cu,
    bf16_t* __restrict__ output,
    std::uint32_t width) {
    __shared__ float s_scores[kClefMaxOptions];
    __shared__ float s_warp[8];
    const std::uint32_t qi = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t begin = opt_cu[qi];
    const std::uint32_t end = opt_cu[qi + 1u];
    const std::uint32_t count = end - begin;
    const bf16_t* bf = base_fields + static_cast<std::size_t>(qi) * width;
    const float inv_sqrt_w = rsqrtf(static_cast<float>(width));

    for (std::uint32_t j = 0u; j < count; ++j) {
        const bf16_t* ro = routed_opts + static_cast<std::size_t>(begin + j) * width;
        float partial = 0.0f;
        for (std::uint32_t c = tid; c < width; c += 256u) {
            partial += bf16_to_f32_dev(ro[c]) * bf16_to_f32_dev(bf[c]);
        }
        const float dot = block_reduce_sum_256(partial, s_warp);
        if (tid == 0u) s_scores[j] = dot * inv_sqrt_w;
    }
    __syncthreads();

    if (tid == 0u) {
        float max_s = -FLT_MAX;
        for (std::uint32_t j = 0u; j < count; ++j) {
            if (s_scores[j] > max_s) max_s = s_scores[j];
        }
        float sum_e = 0.0f;
        for (std::uint32_t j = 0u; j < count; ++j) {
            const float p = expf(s_scores[j] - max_s);
            s_scores[j] = p;
            sum_e += p;
        }
        const float inv_e = 1.0f / sum_e;
        for (std::uint32_t j = 0u; j < count; ++j) s_scores[j] *= inv_e;
    }
    __syncthreads();

    bf16_t* dst = output + static_cast<std::size_t>(qi) * width;
    for (std::uint32_t c = tid; c < width; c += 256u) {
        float acc = 0.0f;
        for (std::uint32_t j = 0u; j < count; ++j) {
            const bf16_t* ro = routed_opts + static_cast<std::size_t>(begin + j) * width;
            acc += s_scores[j] * bf16_to_f32_dev(ro[c]);
        }
        dst[c] = f32_to_bf16_dev(acc);
    }
}

__global__ __launch_bounds__(256) void clef_init_fields_bf16_kernel(
    const bf16_t* __restrict__ base_fields,
    const bf16_t* __restrict__ opt_summary_normed,
    const bf16_t* __restrict__ global_proj,
    const bf16_t* __restrict__ type_embedding,
    const std::uint32_t* __restrict__ type_ids,
    bf16_t* __restrict__ output,
    std::uint32_t width) {
    const std::uint32_t qi = blockIdx.x;
    const std::uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= width) return;
    const std::uint32_t tid = type_ids[qi];
    const std::size_t q_idx = static_cast<std::size_t>(qi) * width + col;
    const std::size_t t_idx = static_cast<std::size_t>(tid) * width + col;
    const float val = bf16_to_f32_dev(base_fields[q_idx]) +
                      bf16_to_f32_dev(opt_summary_normed[q_idx]) +
                      bf16_to_f32_dev(global_proj[col]) +
                      bf16_to_f32_dev(type_embedding[t_idx]);
    output[q_idx] = f32_to_bf16_dev(val);
}

__global__ __launch_bounds__(256) void clef_scorer_prep_bf16_kernel(
    const bf16_t* __restrict__ fields,
    const bf16_t* __restrict__ options,
    const bf16_t* __restrict__ question_vecs,
    const bf16_t* __restrict__ global_vec,
    const bf16_t* __restrict__ lex_vecs,
    const std::uint32_t* __restrict__ opt_to_q,
    bf16_t* __restrict__ features_out,
    float* __restrict__ prior_cos_out,
    float* __restrict__ joint_cos_out,
    std::uint32_t width,
    std::uint32_t hidden_size) {
    __shared__ float smem[8];
    const std::uint32_t oi = blockIdx.x;
    const std::uint32_t qi = opt_to_q[oi];
    const std::uint32_t tid = threadIdx.x;

    const bf16_t* fq = fields + static_cast<std::size_t>(qi) * width;
    const bf16_t* oo = options + static_cast<std::size_t>(oi) * width;
    bf16_t* feat = features_out + static_cast<std::size_t>(oi) * (4u * width);

    float j_dot = 0.0f;
    float j_fq2 = 0.0f;
    float j_oo2 = 0.0f;
    for (std::uint32_t c = tid; c < width; c += 256u) {
        const float f_val = bf16_to_f32_dev(fq[c]);
        const float o_val = bf16_to_f32_dev(oo[c]);
        feat[c] = fq[c];
        feat[width + c] = oo[c];
        feat[2u * width + c] = f32_to_bf16_dev(f_val * o_val);
        feat[3u * width + c] = f32_to_bf16_dev(fabsf(f_val - o_val));
        j_dot += f_val * o_val;
        j_fq2 += f_val * f_val;
        j_oo2 += o_val * o_val;
    }
    const float j_dot_sum = block_reduce_sum_256(j_dot, smem);
    const float j_fq_norm = fmaxf(sqrtf(block_reduce_sum_256(j_fq2, smem)), 1e-8f);
    const float j_oo_norm = fmaxf(sqrtf(block_reduce_sum_256(j_oo2, smem)), 1e-8f);

    const bf16_t* qv = question_vecs + static_cast<std::size_t>(qi) * hidden_size;
    const bf16_t* lv = lex_vecs + static_cast<std::size_t>(oi) * hidden_size;
    float p_dot = 0.0f;
    float p_a2 = 0.0f;
    float p_l2 = 0.0f;
    for (std::uint32_t c = tid; c < hidden_size; c += 256u) {
        const float a_val = bf16_to_f32_dev(qv[c]) + bf16_to_f32_dev(global_vec[c]);
        const float l_val = bf16_to_f32_dev(lv[c]);
        p_dot += a_val * l_val;
        p_a2 += a_val * a_val;
        p_l2 += l_val * l_val;
    }
    const float p_dot_sum = block_reduce_sum_256(p_dot, smem);
    const float p_a_norm = fmaxf(sqrtf(block_reduce_sum_256(p_a2, smem)), 1e-12f);
    const float p_l_norm = fmaxf(sqrtf(block_reduce_sum_256(p_l2, smem)), 1e-12f);

    if (tid == 0u) {
        joint_cos_out[oi] = j_dot_sum / (j_fq_norm * j_oo_norm);
        prior_cos_out[oi] = p_dot_sum / (p_a_norm * p_l_norm);
    }
}

__global__ __launch_bounds__(256) void clef_scorer_combine_f32_kernel(
    const bf16_t* __restrict__ res_hidden,
    const bf16_t* __restrict__ rs3_weight,
    const bf16_t* __restrict__ rs3_bias,
    const float* __restrict__ prior_cos,
    const float* __restrict__ joint_cos,
    float prior_scale,
    float joint_scale,
    float residual_gate,
    float* __restrict__ logits_out,
    std::uint32_t width) {
    __shared__ float smem[8];
    const std::uint32_t oi = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const bf16_t* rh = res_hidden + static_cast<std::size_t>(oi) * width;
    float partial = 0.0f;
    for (std::uint32_t c = tid; c < width; c += 256u) {
        partial += bf16_to_f32_dev(rh[c]) * bf16_to_f32_dev(rs3_weight[c]);
    }
    const float dot = block_reduce_sum_256(partial, smem);
    if (tid == 0u) {
        const float res = dot + bf16_to_f32_dev(rs3_bias[0]);
        const float prior = prior_scale * prior_cos[oi];
        const float joint = joint_scale * joint_cos[oi] + res;
        logits_out[oi] = prior + residual_gate * joint;
    }
}

__global__ __launch_bounds__(256) void clef_scatter_hn_pages_bf16_kernel(
    const bf16_t* __restrict__ hn_chunk,
    const std::uint32_t* __restrict__ slot_ids,
    std::uint32_t page_tokens,
    std::uint32_t hidden_size,
    bf16_t* __restrict__ page_pool) {
    const std::uint32_t page_idx = blockIdx.x;
    const std::uint32_t tok_in_page = blockIdx.y;
    const std::uint32_t slot = slot_ids[page_idx];
    const std::size_t src_row = static_cast<std::size_t>(page_idx) * page_tokens + tok_in_page;
    const std::size_t dst_row = static_cast<std::size_t>(slot) * page_tokens + tok_in_page;
    const bf16_t* src = hn_chunk + src_row * hidden_size;
    bf16_t* dst = page_pool + dst_row * hidden_size;
    for (std::uint32_t c = threadIdx.x; c < hidden_size; c += 256u) {
        dst[c] = src[c];
    }
}

__global__ __launch_bounds__(256) void clef_gather_hn_pages_bf16_kernel(
    const bf16_t* __restrict__ page_pool,
    const std::uint32_t* __restrict__ slot_ids,
    std::uint32_t page_tokens,
    std::uint32_t hidden_size,
    bf16_t* __restrict__ hn_out) {
    const std::uint32_t page_idx = blockIdx.x;
    const std::uint32_t tok_in_page = blockIdx.y;
    const std::uint32_t slot = slot_ids[page_idx];
    const std::size_t src_row = static_cast<std::size_t>(slot) * page_tokens + tok_in_page;
    const std::size_t dst_row = static_cast<std::size_t>(page_idx) * page_tokens + tok_in_page;
    const bf16_t* src = page_pool + src_row * hidden_size;
    bf16_t* dst = hn_out + dst_row * hidden_size;
    for (std::uint32_t c = threadIdx.x; c < hidden_size; c += 256u) {
        dst[c] = src[c];
    }
}

}

hipError_t launch_clef_layernorm_bf16(
    const bf16_t* input,
    const bf16_t* weight,
    const bf16_t* bias,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u) return hipSuccess;
    hipLaunchKernelGGL(clef_layernorm_bf16_kernel, dim3(rows), dim3(256u), 0, stream,
                       input, weight, bias, output, dim, eps);
    return hipGetLastError();
}

hipError_t launch_clef_bias_act_res_bf16(
    const bf16_t* input,
    const bf16_t* bias,
    const bf16_t* residual,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t cols,
    bool apply_gelu,
    bool add_residual,
    hipStream_t stream) {
    if (rows == 0u || cols == 0u) return hipSuccess;
    const std::uint32_t total = rows * cols;
    const std::uint32_t blocks = (total + 255u) / 256u;
    const std::uint32_t flags = (apply_gelu ? 1u : 0u) | (add_residual ? 2u : 0u);
    hipLaunchKernelGGL(clef_bias_act_res_bf16_kernel, dim3(blocks), dim3(256u), 0, stream,
                       input, bias, residual, output, total, cols, flags);
    return hipGetLastError();
}

hipError_t launch_clef_span_mean_bf16(
    const bf16_t* src,
    const std::uint32_t* span_begins,
    const std::uint32_t* span_ends,
    bf16_t* output,
    std::uint32_t num_spans,
    std::uint32_t dim,
    hipStream_t stream) {
    if (num_spans == 0u || dim == 0u) return hipSuccess;
    const dim3 grid(num_spans, (dim + 255u) / 256u);
    hipLaunchKernelGGL(clef_span_mean_bf16_kernel, grid, dim3(256u), 0, stream,
                       src, span_begins, span_ends, output, dim);
    return hipGetLastError();
}

hipError_t launch_clef_lex_span_mean_bf16(
    const bf16_t* lm_head,
    const std::int32_t* lex_ids,
    const std::uint32_t* lex_offsets,
    bf16_t* output,
    std::uint32_t num_options,
    std::uint32_t dim,
    hipStream_t stream) {
    if (num_options == 0u || dim == 0u) return hipSuccess;
    const dim3 grid(num_options, (dim + 255u) / 256u);
    hipLaunchKernelGGL(clef_lex_span_mean_bf16_kernel, grid, dim3(256u), 0, stream,
                       lm_head, lex_ids, lex_offsets, output, dim);
    return hipGetLastError();
}

hipError_t launch_clef_init_option_queries_bf16(
    const bf16_t* opt_ctx_proj,
    const bf16_t* opt_lex_proj,
    const bf16_t* opt_q_proj,
    const std::uint32_t* opt_to_q,
    bf16_t* output,
    std::uint32_t num_options,
    std::uint32_t width,
    hipStream_t stream) {
    if (num_options == 0u || width == 0u) return hipSuccess;
    const dim3 grid(num_options, (width + 255u) / 256u);
    hipLaunchKernelGGL(clef_init_option_queries_bf16_kernel, grid, dim3(256u), 0, stream,
                       opt_ctx_proj, opt_lex_proj, opt_q_proj, opt_to_q, output, width);
    return hipGetLastError();
}

hipError_t launch_clef_mha_bf16(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* output,
    std::uint32_t nq,
    std::uint32_t nkv,
    std::uint32_t num_heads,
    std::uint32_t head_dim,
    hipStream_t stream) {
    if (nq == 0u || nkv == 0u || num_heads == 0u || head_dim == 0u) return hipSuccess;
    if (head_dim > 128u || num_heads > UINT32_MAX / head_dim) return hipErrorInvalidValue;
    const std::uint32_t width = num_heads * head_dim;
    const dim3 grid(nq, num_heads);
    if (head_dim == 64u) {
        hipLaunchKernelGGL(clef_mha_hd64_bf16_kernel, grid, dim3(32u), 0, stream,
                           q, k, v, output, nkv, width);
    } else {
        hipLaunchKernelGGL(clef_mha_generic_bf16_kernel, grid, dim3(32u), 0, stream,
                           q, k, v, output, nkv, width, head_dim);
    }
    return hipGetLastError();
}

hipError_t launch_clef_option_summary_pool_bf16(
    const bf16_t* routed_opts,
    const bf16_t* base_fields,
    const std::uint32_t* opt_cu,
    bf16_t* output,
    std::uint32_t num_questions,
    std::uint32_t width,
    hipStream_t stream) {
    if (num_questions == 0u || width == 0u) return hipSuccess;
    hipLaunchKernelGGL(clef_option_summary_pool_bf16_kernel, dim3(num_questions), dim3(256u), 0,
                       stream, routed_opts, base_fields, opt_cu, output, width);
    return hipGetLastError();
}

hipError_t launch_clef_init_fields_bf16(
    const bf16_t* base_fields,
    const bf16_t* opt_summary_normed,
    const bf16_t* global_proj,
    const bf16_t* type_embedding,
    const std::uint32_t* type_ids,
    bf16_t* output,
    std::uint32_t num_questions,
    std::uint32_t width,
    hipStream_t stream) {
    if (num_questions == 0u || width == 0u) return hipSuccess;
    const dim3 grid(num_questions, (width + 255u) / 256u);
    hipLaunchKernelGGL(clef_init_fields_bf16_kernel, grid, dim3(256u), 0, stream,
                       base_fields, opt_summary_normed, global_proj, type_embedding, type_ids,
                       output, width);
    return hipGetLastError();
}

hipError_t launch_clef_scorer_prep_bf16(
    const bf16_t* fields,
    const bf16_t* options,
    const bf16_t* question_vecs,
    const bf16_t* global_vec,
    const bf16_t* lex_vecs,
    const std::uint32_t* opt_to_q,
    bf16_t* features_out,
    float* prior_cos_out,
    float* joint_cos_out,
    std::uint32_t num_options,
    std::uint32_t width,
    std::uint32_t hidden_size,
    hipStream_t stream) {
    if (num_options == 0u) return hipSuccess;
    hipLaunchKernelGGL(clef_scorer_prep_bf16_kernel, dim3(num_options), dim3(256u), 0, stream,
                       fields, options, question_vecs, global_vec, lex_vecs, opt_to_q,
                       features_out, prior_cos_out, joint_cos_out, width, hidden_size);
    return hipGetLastError();
}

hipError_t launch_clef_scorer_combine_f32(
    const bf16_t* res_hidden,
    const bf16_t* rs3_weight,
    const bf16_t* rs3_bias,
    const float* prior_cos,
    const float* joint_cos,
    float prior_scale,
    float joint_scale,
    float residual_gate,
    float* logits_out,
    std::uint32_t num_options,
    std::uint32_t width,
    hipStream_t stream) {
    if (num_options == 0u) return hipSuccess;
    hipLaunchKernelGGL(clef_scorer_combine_f32_kernel, dim3(num_options), dim3(256u), 0, stream,
                       res_hidden, rs3_weight, rs3_bias, prior_cos, joint_cos, prior_scale,
                       joint_scale, residual_gate, logits_out, width);
    return hipGetLastError();
}

hipError_t launch_clef_scatter_hn_pages_bf16(
    const bf16_t* hn_chunk,
    const std::uint32_t* slot_ids,
    std::uint32_t num_pages,
    std::uint32_t page_tokens,
    std::uint32_t hidden_size,
    bf16_t* page_pool,
    hipStream_t stream) {
    if (num_pages == 0u || page_tokens == 0u || hidden_size == 0u) return hipSuccess;
    const dim3 grid(num_pages, page_tokens);
    hipLaunchKernelGGL(clef_scatter_hn_pages_bf16_kernel, grid, dim3(256u), 0, stream,
                       hn_chunk, slot_ids, page_tokens, hidden_size, page_pool);
    return hipGetLastError();
}

hipError_t launch_clef_gather_hn_pages_bf16(
    const bf16_t* page_pool,
    const std::uint32_t* slot_ids,
    std::uint32_t num_pages,
    std::uint32_t page_tokens,
    std::uint32_t hidden_size,
    bf16_t* hn_out,
    hipStream_t stream) {
    if (num_pages == 0u || page_tokens == 0u || hidden_size == 0u) return hipSuccess;
    const dim3 grid(num_pages, page_tokens);
    hipLaunchKernelGGL(clef_gather_hn_pages_bf16_kernel, grid, dim3(256u), 0, stream,
                       page_pool, slot_ids, page_tokens, hidden_size, hn_out);
    return hipGetLastError();
}

}
