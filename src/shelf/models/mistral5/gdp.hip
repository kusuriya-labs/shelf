#include <shelf/models/mistral5/gdp.h>

#include <cmath>
#include <cstdint>

namespace shelf::mistral5 {
namespace {

__device__ __forceinline__ float bf16_to_f32_gdp(bf16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v.data) << 16u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ bf16_t f32_to_bf16_gdp(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return bf16_t{static_cast<std::uint16_t>((bits >> 16u) | 0x0040u)};
    }
    const std::uint32_t lsb = (bits >> 16u) & 1u;
    const std::uint32_t rounded = bits + 0x7fffu + lsb;
    return bf16_t{static_cast<std::uint16_t>(rounded >> 16u)};
}

__device__ __forceinline__ float silu_gdp(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_gdp(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float wave32_sum_gdp(float x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

__global__ void __launch_bounds__(256) mistral5_gdp_conv1d_silu_k4_kernel(
    const bf16_t* __restrict__ input,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ conv_state,
    bf16_t* __restrict__ output,
    std::uint32_t rows,
    std::uint32_t channels) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    const bf16_t* w = weight + static_cast<std::size_t>(c) * 4u;
    const float w0 = bf16_to_f32_gdp(w[0]);
    const float w1 = bf16_to_f32_gdp(w[1]);
    const float w2 = bf16_to_f32_gdp(w[2]);
    const float w3 = bf16_to_f32_gdp(w[3]);

    bf16_t* st = conv_state + static_cast<std::size_t>(c) * 3u;
    float h0 = bf16_to_f32_gdp(st[0]);
    float h1 = bf16_to_f32_gdp(st[1]);
    float h2 = bf16_to_f32_gdp(st[2]);

    for (std::uint32_t t = 0u; t < rows; ++t) {
        const float x = bf16_to_f32_gdp(input[static_cast<std::size_t>(t) * channels + c]);
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        output[static_cast<std::size_t>(t) * channels + c] = f32_to_bf16_gdp(silu_gdp(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    st[0] = f32_to_bf16_gdp(h0);
    st[1] = f32_to_bf16_gdp(h1);
    st[2] = f32_to_bf16_gdp(h2);
}

__global__ void __launch_bounds__(256) mistral5_gdp_conv1d_silu_generic_kernel(
    const bf16_t* __restrict__ input,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ conv_state,
    bf16_t* __restrict__ output,
    std::uint32_t rows,
    std::uint32_t channels,
    std::uint32_t kernel_size) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const std::uint32_t hist = kernel_size > 1u ? (kernel_size - 1u) : 0u;
    const bf16_t* w = weight + static_cast<std::size_t>(c) * kernel_size;
    bf16_t* st = conv_state + static_cast<std::size_t>(c) * (hist > 0u ? hist : 1u);

    for (std::uint32_t t = 0u; t < rows; ++t) {
        const float x = bf16_to_f32_gdp(input[static_cast<std::size_t>(t) * channels + c]);
        float y = bf16_to_f32_gdp(w[kernel_size - 1u]) * x;
        for (std::uint32_t j = 0u; j < hist; ++j) {
            y += bf16_to_f32_gdp(w[j]) * bf16_to_f32_gdp(st[j]);
        }
        output[static_cast<std::size_t>(t) * channels + c] = f32_to_bf16_gdp(silu_gdp(y));
        if (hist > 0u) {
            for (std::uint32_t j = 0u; j + 1u < hist; ++j) {
                st[j] = st[j + 1u];
            }
            st[hist - 1u] = f32_to_bf16_gdp(x);
        }
    }
}

__global__ void __launch_bounds__(256) mistral5_gdp_gates_kernel(
    const bf16_t* __restrict__ decay_logits,
    const bf16_t* __restrict__ beta_logits,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ log_decay_out,
    float* __restrict__ beta_out,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t num_householder,
    std::uint32_t has_lower_bound,
    float lower_bound) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t total = rows * num_heads;
    if (idx >= total) return;
    const std::uint32_t t = idx / num_heads;
    const std::uint32_t h = idx % num_heads;

    const float dec_in = bf16_to_f32_gdp(decay_logits[idx]) + dt_bias[h];
    const float sp = dec_in <= 20.0f ? logf(1.0f + expf(dec_in)) : dec_in;
    float ld = -expf(a_log[h]) * sp;
    if (has_lower_bound != 0u && ld < lower_bound) {
        ld = lower_bound;
    }
    log_decay_out[idx] = ld;

    const std::size_t b_base = (static_cast<std::size_t>(t) * num_heads + h) * num_householder;
    for (std::uint32_t u = 0u; u < num_householder; ++u) {
        beta_out[b_base + u] = sigmoid_gdp(bf16_to_f32_gdp(beta_logits[b_base + u]));
    }
}

__global__ void __launch_bounds__(32) mistral5_gdp_recurrence_k128_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ beta,
    float* __restrict__ ssm_state,
    bf16_t* __restrict__ output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder) {
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t vi = blockIdx.x;
    const std::uint32_t lane = threadIdx.x;

    float* s_row = ssm_state + (static_cast<std::size_t>(h) * v_head_dim + vi) * qk_head_dim;
    const std::uint32_t k0 = lane;
    const std::uint32_t k1 = lane + 32u;
    const std::uint32_t k2 = lane + 64u;
    const std::uint32_t k3 = lane + 96u;
    float s0 = k0 < qk_head_dim ? s_row[k0] : 0.0f;
    float s1 = k1 < qk_head_dim ? s_row[k1] : 0.0f;
    float s2 = k2 < qk_head_dim ? s_row[k2] : 0.0f;
    float s3 = k3 < qk_head_dim ? s_row[k3] : 0.0f;

    const float q_scale = rsqrtf(static_cast<float>(qk_head_dim));
    const float l2_eps = 1e-6f;

    for (std::uint32_t t = 0u; t < rows; ++t) {
        const float decay = expf(log_decay[static_cast<std::size_t>(t) * num_heads + h]);
        s0 *= decay;
        s1 *= decay;
        s2 *= decay;
        s3 *= decay;

        const std::size_t k_head_base =
            (static_cast<std::size_t>(t) * num_heads + h) * num_householder * qk_head_dim;
        const std::size_t v_head_base =
            (static_cast<std::size_t>(t) * num_heads + h) * num_householder * v_head_dim;
        const std::size_t b_head_base =
            (static_cast<std::size_t>(t) * num_heads + h) * num_householder;

        for (std::uint32_t u = 0u; u < num_householder; ++u) {
            const bf16_t* ku = k + k_head_base + static_cast<std::size_t>(u) * qk_head_dim;
            const float kv0 = k0 < qk_head_dim ? bf16_to_f32_gdp(ku[k0]) : 0.0f;
            const float kv1 = k1 < qk_head_dim ? bf16_to_f32_gdp(ku[k1]) : 0.0f;
            const float kv2 = k2 < qk_head_dim ? bf16_to_f32_gdp(ku[k2]) : 0.0f;
            const float kv3 = k3 < qk_head_dim ? bf16_to_f32_gdp(ku[k3]) : 0.0f;
            const float knorm = rsqrtf(wave32_sum_gdp(kv0 * kv0 + kv1 * kv1 + kv2 * kv2 + kv3 * kv3) + l2_eps);
            const float kh0 = kv0 * knorm;
            const float kh1 = kv1 * knorm;
            const float kh2 = kv2 * knorm;
            const float kh3 = kv3 * knorm;

            const float sk = wave32_sum_gdp(s0 * kh0 + s1 * kh1 + s2 * kh2 + s3 * kh3);
            const float vv = bf16_to_f32_gdp(v[v_head_base + static_cast<std::size_t>(u) * v_head_dim + vi]);
            const float delta = beta[b_head_base + u] * (vv - sk);
            s0 += delta * kh0;
            s1 += delta * kh1;
            s2 += delta * kh2;
            s3 += delta * kh3;
        }

        const bf16_t* q_row = q + (static_cast<std::size_t>(t) * num_heads + h) * qk_head_dim;
        const float qv0 = k0 < qk_head_dim ? bf16_to_f32_gdp(q_row[k0]) : 0.0f;
        const float qv1 = k1 < qk_head_dim ? bf16_to_f32_gdp(q_row[k1]) : 0.0f;
        const float qv2 = k2 < qk_head_dim ? bf16_to_f32_gdp(q_row[k2]) : 0.0f;
        const float qv3 = k3 < qk_head_dim ? bf16_to_f32_gdp(q_row[k3]) : 0.0f;
        const float qnorm = rsqrtf(wave32_sum_gdp(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3) + l2_eps) * q_scale;
        const float out_v = wave32_sum_gdp(s0 * qv0 + s1 * qv1 + s2 * qv2 + s3 * qv3) * qnorm;
        if (lane == 0u) {
            output[(static_cast<std::size_t>(t) * num_heads + h) * v_head_dim + vi] =
                f32_to_bf16_gdp(out_v);
        }
    }

    if (k0 < qk_head_dim) s_row[k0] = s0;
    if (k1 < qk_head_dim) s_row[k1] = s1;
    if (k2 < qk_head_dim) s_row[k2] = s2;
    if (k3 < qk_head_dim) s_row[k3] = s3;
}

__global__ void __launch_bounds__(32) mistral5_gdp_recurrence_generic_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ beta,
    float* __restrict__ ssm_state,
    bf16_t* __restrict__ output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder) {
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t vi = blockIdx.x;
    const std::uint32_t lane = threadIdx.x;
    float* s_row = ssm_state + (static_cast<std::size_t>(h) * v_head_dim + vi) * qk_head_dim;
    const float q_scale = rsqrtf(static_cast<float>(qk_head_dim));
    const float l2_eps = 1e-6f;

    for (std::uint32_t t = 0u; t < rows; ++t) {
        const float decay = expf(log_decay[static_cast<std::size_t>(t) * num_heads + h]);
        for (std::uint32_t ki = lane; ki < qk_head_dim; ki += 32u) {
            s_row[ki] *= decay;
        }
        const std::size_t k_head_base =
            (static_cast<std::size_t>(t) * num_heads + h) * num_householder * qk_head_dim;
        const std::size_t v_head_base =
            (static_cast<std::size_t>(t) * num_heads + h) * num_householder * v_head_dim;
        const std::size_t b_head_base =
            (static_cast<std::size_t>(t) * num_heads + h) * num_householder;

        for (std::uint32_t u = 0u; u < num_householder; ++u) {
            const bf16_t* ku = k + k_head_base + static_cast<std::size_t>(u) * qk_head_dim;
            float ksq = 0.0f;
            for (std::uint32_t ki = lane; ki < qk_head_dim; ki += 32u) {
                const float kv = bf16_to_f32_gdp(ku[ki]);
                ksq += kv * kv;
            }
            const float knorm = rsqrtf(wave32_sum_gdp(ksq) + l2_eps);
            float sk_part = 0.0f;
            for (std::uint32_t ki = lane; ki < qk_head_dim; ki += 32u) {
                sk_part += s_row[ki] * (bf16_to_f32_gdp(ku[ki]) * knorm);
            }
            const float sk = wave32_sum_gdp(sk_part);
            const float vv = bf16_to_f32_gdp(v[v_head_base + static_cast<std::size_t>(u) * v_head_dim + vi]);
            const float delta = beta[b_head_base + u] * (vv - sk);
            for (std::uint32_t ki = lane; ki < qk_head_dim; ki += 32u) {
                s_row[ki] += delta * (bf16_to_f32_gdp(ku[ki]) * knorm);
            }
        }

        const bf16_t* q_row = q + (static_cast<std::size_t>(t) * num_heads + h) * qk_head_dim;
        float qsq = 0.0f;
        for (std::uint32_t ki = lane; ki < qk_head_dim; ki += 32u) {
            const float qv = bf16_to_f32_gdp(q_row[ki]);
            qsq += qv * qv;
        }
        const float qnorm = rsqrtf(wave32_sum_gdp(qsq) + l2_eps) * q_scale;
        float out_part = 0.0f;
        for (std::uint32_t ki = lane; ki < qk_head_dim; ki += 32u) {
            out_part += s_row[ki] * (bf16_to_f32_gdp(q_row[ki]) * qnorm);
        }
        const float out_v = wave32_sum_gdp(out_part);
        if (lane == 0u) {
            output[(static_cast<std::size_t>(t) * num_heads + h) * v_head_dim + vi] =
                f32_to_bf16_gdp(out_v);
        }
    }
}

__global__ void __launch_bounds__(32) mistral5_gdp_mamba2_gated_rmsnorm_kernel(
    const bf16_t* __restrict__ rec_out,
    const bf16_t* __restrict__ gate,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ output,
    std::uint32_t num_heads,
    std::uint32_t v_head_dim,
    float eps) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t lane = threadIdx.x;
    const std::size_t base = (static_cast<std::size_t>(row) * num_heads + h) * v_head_dim;
    const std::size_t w_base = static_cast<std::size_t>(h) * v_head_dim;

    float sum_sq = 0.0f;
    for (std::uint32_t d = lane; d < v_head_dim; d += 32u) {
        const float x = bf16_to_f32_gdp(rec_out[base + d]);
        const float g = bf16_to_f32_gdp(gate[base + d]);
        const float gated = x * silu_gdp(g);
        sum_sq += gated * gated;
    }
    const float inv_rms = rsqrtf(wave32_sum_gdp(sum_sq) / static_cast<float>(v_head_dim) + eps);
    for (std::uint32_t d = lane; d < v_head_dim; d += 32u) {
        const float x = bf16_to_f32_gdp(rec_out[base + d]);
        const float g = bf16_to_f32_gdp(gate[base + d]);
        const float gated = x * silu_gdp(g);
        const float w = bf16_to_f32_gdp(weight[w_base + d]);
        output[base + d] = f32_to_bf16_gdp(gated * inv_rms * w);
    }
}

}

hipError_t launch_gdp_conv1d_silu(
    const bf16_t* input,
    const bf16_t* weight,
    bf16_t* conv_state,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t channels,
    std::uint32_t kernel_size,
    hipStream_t stream) {
    if (rows == 0u || channels == 0u) return hipSuccess;
    const dim3 grid((channels + 255u) / 256u);
    if (kernel_size == 4u) {
        hipLaunchKernelGGL(
            mistral5_gdp_conv1d_silu_k4_kernel, grid, dim3(256u), 0u, stream,
            input, weight, conv_state, output, rows, channels);
    } else {
        hipLaunchKernelGGL(
            mistral5_gdp_conv1d_silu_generic_kernel, grid, dim3(256u), 0u, stream,
            input, weight, conv_state, output, rows, channels, kernel_size);
    }
    return hipGetLastError();
}

hipError_t launch_gdp_gates(
    const bf16_t* decay_logits,
    const bf16_t* beta_logits,
    const float* a_log,
    const float* dt_bias,
    float* log_decay_out,
    float* beta_out,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream) {
    const std::uint32_t total = rows * num_heads;
    if (total == 0u) return hipSuccess;
    const dim3 grid((total + 255u) / 256u);
    hipLaunchKernelGGL(
        mistral5_gdp_gates_kernel, grid, dim3(256u), 0u, stream,
        decay_logits, beta_logits, a_log, dt_bias, log_decay_out, beta_out,
        rows, num_heads, num_householder, has_lower_bound ? 1u : 0u, lower_bound);
    return hipGetLastError();
}

hipError_t launch_gdp_recurrence(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const float* log_decay,
    const float* beta,
    float* ssm_state,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    hipStream_t stream) {
    if (rows == 0u || num_heads == 0u || v_head_dim == 0u) return hipSuccess;
    const dim3 grid(v_head_dim, num_heads, 1u);
    if (qk_head_dim <= 128u) {
        hipLaunchKernelGGL(
            mistral5_gdp_recurrence_k128_kernel, grid, dim3(32u), 0u, stream,
            q, k, v, log_decay, beta, ssm_state, output,
            rows, num_heads, qk_head_dim, v_head_dim, num_householder);
    } else {
        hipLaunchKernelGGL(
            mistral5_gdp_recurrence_generic_kernel, grid, dim3(32u), 0u, stream,
            q, k, v, log_decay, beta, ssm_state, output,
            rows, num_heads, qk_head_dim, v_head_dim, num_householder);
    }
    return hipGetLastError();
}

hipError_t launch_gdp_mamba2_gated_rmsnorm(
    const bf16_t* rec_out,
    const bf16_t* gate,
    const bf16_t* weight,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t v_head_dim,
    float eps,
    hipStream_t stream) {
    if (rows == 0u || num_heads == 0u) return hipSuccess;
    const dim3 grid(num_heads, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_gdp_mamba2_gated_rmsnorm_kernel, grid, dim3(32u), 0u, stream,
        rec_out, gate, weight, output, num_heads, v_head_dim, eps);
    return hipGetLastError();
}

}
