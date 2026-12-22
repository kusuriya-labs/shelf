#include <shelf/models/mistral5/kernels/gdp.h>
#include <shelf/components/gpu_mcu/infrastructure/launch_recorder.h>

#include <cmath>
#include <cstdint>

namespace shelf::mistral5 {
SHELF_M5_KERNEL_NS_BEGIN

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

using half8_t = _Float16 __attribute__((ext_vector_type(8)));
using float8_t = float __attribute__((ext_vector_type(8)));

#if defined(__gfx1200__) || defined(__gfx1201__)
__device__ __forceinline__ float wave32_max_gdp(float x) {
    x = fmaxf(x, __shfl_xor(x, 16, 32));
    x = fmaxf(x, __shfl_xor(x, 8, 32));
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    return x;
}
#endif

__global__ void __launch_bounds__(256) mistral5_gdp_conv1d_silu_k4_prefill_kernel(
    const bf16_t* __restrict__ input,
    const bf16_t* __restrict__ weight,
    const bf16_t* __restrict__ conv_state,
    bf16_t* __restrict__ output,
    std::uint32_t rows,
    std::uint32_t channels) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const std::uint32_t t0 = blockIdx.y * 32u;
    if (t0 >= rows) return;
    const std::uint32_t t_end = (rows - t0) < 32u ? rows : (t0 + 32u);

    const bf16_t* w = weight + static_cast<std::size_t>(c) * 4u;
    const float w0 = bf16_to_f32_gdp(w[0]);
    const float w1 = bf16_to_f32_gdp(w[1]);
    const float w2 = bf16_to_f32_gdp(w[2]);
    const float w3 = bf16_to_f32_gdp(w[3]);

    float h0, h1, h2;
    if (t0 == 0u) {
        const bf16_t* st = conv_state + static_cast<std::size_t>(c) * 3u;
        h0 = bf16_to_f32_gdp(st[0]);
        h1 = bf16_to_f32_gdp(st[1]);
        h2 = bf16_to_f32_gdp(st[2]);
    } else {
        h0 = bf16_to_f32_gdp(input[static_cast<std::size_t>(t0 - 3u) * channels + c]);
        h1 = bf16_to_f32_gdp(input[static_cast<std::size_t>(t0 - 2u) * channels + c]);
        h2 = bf16_to_f32_gdp(input[static_cast<std::size_t>(t0 - 1u) * channels + c]);
    }

    for (std::uint32_t t = t0; t < t_end; ++t) {
        const float x = bf16_to_f32_gdp(input[static_cast<std::size_t>(t) * channels + c]);
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        output[static_cast<std::size_t>(t) * channels + c] = f32_to_bf16_gdp(silu_gdp(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
}

__global__ void __launch_bounds__(256) mistral5_gdp_conv1d_k4_update_state_kernel(
    const bf16_t* __restrict__ input,
    bf16_t* __restrict__ conv_state,
    std::uint32_t rows,
    std::uint32_t channels) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    bf16_t* st = conv_state + static_cast<std::size_t>(c) * 3u;
    st[0] = input[static_cast<std::size_t>(rows - 3u) * channels + c];
    st[1] = input[static_cast<std::size_t>(rows - 2u) * channels + c];
    st[2] = input[static_cast<std::size_t>(rows - 1u) * channels + c];
}

__global__ void __launch_bounds__(256) mistral5_gdp_conv1d_silu_k4_kernel(
    const bf16_t* __restrict__ input,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ conv_state,
    bf16_t* __restrict__ conv_snapshots,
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
    const std::size_t snap_slot_stride = static_cast<std::size_t>(channels) * 3u;

    for (std::uint32_t t = 0u; t < rows; ++t) {
        const float x = bf16_to_f32_gdp(input[static_cast<std::size_t>(t) * channels + c]);
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        output[static_cast<std::size_t>(t) * channels + c] = f32_to_bf16_gdp(silu_gdp(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (conv_snapshots != nullptr && t < kGdpSnapshotSlots) {
            bf16_t* dst = conv_snapshots + static_cast<std::size_t>(t) * snap_slot_stride +
                          static_cast<std::size_t>(c) * 3u;
            dst[0] = f32_to_bf16_gdp(h0);
            dst[1] = f32_to_bf16_gdp(h1);
            dst[2] = f32_to_bf16_gdp(h2);
        }
    }

    st[0] = f32_to_bf16_gdp(h0);
    st[1] = f32_to_bf16_gdp(h1);
    st[2] = f32_to_bf16_gdp(h2);
}

__global__ void __launch_bounds__(256) mistral5_gdp_conv1d_silu_generic_kernel(
    const bf16_t* __restrict__ input,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ conv_state,
    bf16_t* __restrict__ conv_snapshots,
    bf16_t* __restrict__ output,
    std::uint32_t rows,
    std::uint32_t channels,
    std::uint32_t kernel_size) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const std::uint32_t hist = kernel_size > 1u ? (kernel_size - 1u) : 0u;
    const std::uint32_t hist_stride = hist > 0u ? hist : 1u;
    const bf16_t* w = weight + static_cast<std::size_t>(c) * kernel_size;
    bf16_t* st = conv_state + static_cast<std::size_t>(c) * hist_stride;
    const std::size_t snap_slot_stride = static_cast<std::size_t>(channels) * hist_stride;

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
        if (conv_snapshots != nullptr && t < kGdpSnapshotSlots) {
            bf16_t* dst = conv_snapshots + static_cast<std::size_t>(t) * snap_slot_stride +
                          static_cast<std::size_t>(c) * hist_stride;
            for (std::uint32_t j = 0u; j < hist_stride; ++j) {
                dst[j] = st[j];
            }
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
    const float sp = dec_in <= 20.0f ? log1pf(expf(dec_in)) : dec_in;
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
    float* __restrict__ ssm_snapshots,
    bf16_t* __restrict__ output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder) {
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t vi = blockIdx.x;
    const std::uint32_t lane = threadIdx.x;

    const std::size_t row_off = (static_cast<std::size_t>(h) * v_head_dim + vi) * qk_head_dim;
    const std::size_t snap_slot_stride =
        static_cast<std::size_t>(num_heads) * v_head_dim * qk_head_dim;
    float* s_row = ssm_state + row_off;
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
        if (ssm_snapshots != nullptr && t < kGdpSnapshotSlots) {
            float* snap_row = ssm_snapshots + static_cast<std::size_t>(t) * snap_slot_stride + row_off;
            if (k0 < qk_head_dim) snap_row[k0] = s0;
            if (k1 < qk_head_dim) snap_row[k1] = s1;
            if (k2 < qk_head_dim) snap_row[k2] = s2;
            if (k3 < qk_head_dim) snap_row[k3] = s3;
        }
    }

    if (k0 < qk_head_dim) s_row[k0] = s0;
    if (k1 < qk_head_dim) s_row[k1] = s1;
    if (k2 < qk_head_dim) s_row[k2] = s2;
    if (k3 < qk_head_dim) s_row[k3] = s3;
}

// S3-B Decode (M=1..16): Wave32 register-resident GDP (n_h=3, qk_head_dim=128).
// Each block processes 1 head x 8 V-rows (4 waves x 2 V-rows/wave), loading S once via
// 128-bit float4 into 8 VGPRs/lane, parallelizing L2-norm of k[0..2] & q across the 4 waves,
// applying strict-FP32 decay + 3 consecutive Householder updates + q readout in registers,
// and writing S back once.
__global__ void __launch_bounds__(128) mistral5_gdp_decode_wave32_nh3_k128_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ beta,
    const bf16_t* __restrict__ decay_logits,
    const bf16_t* __restrict__ beta_logits,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    std::uint32_t has_lower_bound,
    float lower_bound,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    bf16_t* __restrict__ output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t v_head_dim) {
    __shared__ float s_k[3][128];
    __shared__ float s_q[128];
    __shared__ float s_v[3][8];
    __shared__ float s_beta[3];
    __shared__ float s_decay;

    const std::uint32_t h = blockIdx.y;
    const std::uint32_t v_base = blockIdx.x * 8u;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t vi0 = v_base + wave * 2u;
    const std::uint32_t vi1 = vi0 + 1u;

    const std::size_t row0_off = (static_cast<std::size_t>(h) * v_head_dim + vi0) * 128u;
    const std::size_t row1_off = (static_cast<std::size_t>(h) * v_head_dim + vi1) * 128u;
    const std::size_t snap_slot_stride =
        static_cast<std::size_t>(num_heads) * v_head_dim * 128u;
    float* s_row0 = ssm_state + row0_off;
    float* s_row1 = ssm_state + row1_off;

    float4 sA = *reinterpret_cast<const float4*>(s_row0 + lane * 4u);
    float4 sB = *reinterpret_cast<const float4*>(s_row1 + lane * 4u);

    constexpr float kQScale = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float kL2Eps = 1e-6f;
    const float a_log_h = (log_decay == nullptr) ? a_log[h] : 0.0f;
    const float dt_bias_h = (log_decay == nullptr) ? dt_bias[h] : 0.0f;

    for (std::uint32_t t = 0u; t < rows; ++t) {
        const std::size_t th = static_cast<std::size_t>(t) * num_heads + h;
        const std::size_t k_head_base = th * 3u * 128u;
        const std::size_t v_head_base = th * 3u * v_head_dim;
        const std::size_t b_head_base = th * 3u;

        // Parallel 4-wave L2 normalization: waves 0..2 normalize k[0..2], wave 3 normalizes q.
        const bf16_t* src_vec = (wave < 3u)
            ? (k + k_head_base + static_cast<std::size_t>(wave) * 128u)
            : (q + th * 128u);
        const std::uint32_t d0 = lane * 4u;
        const float x0 = bf16_to_f32_gdp(src_vec[d0]);
        const float x1 = bf16_to_f32_gdp(src_vec[d0 + 1u]);
        const float x2 = bf16_to_f32_gdp(src_vec[d0 + 2u]);
        const float x3 = bf16_to_f32_gdp(src_vec[d0 + 3u]);
        const float nsq = wave32_sum_gdp(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
        const float inv_n = rsqrtf(nsq + kL2Eps) * (wave < 3u ? 1.0f : kQScale);
        float* dst_lds = (wave < 3u) ? s_k[wave] : s_q;
        dst_lds[d0] = x0 * inv_n;
        dst_lds[d0 + 1u] = x1 * inv_n;
        dst_lds[d0 + 2u] = x2 * inv_n;
        dst_lds[d0 + 3u] = x3 * inv_n;

        if (tid < 24u) {
            const std::uint32_t u = tid >> 3u;
            const std::uint32_t vl = tid & 7u;
            s_v[u][vl] = bf16_to_f32_gdp(v[v_head_base + static_cast<std::size_t>(u) * v_head_dim + v_base + vl]);
        }
        if (tid == 0u) {
            float ld = 0.0f;
            if (log_decay != nullptr) {
                ld = log_decay[th];
            } else {
                const float dec_in = bf16_to_f32_gdp(decay_logits[th]) + dt_bias_h;
                const float sp = dec_in <= 20.0f ? log1pf(expf(dec_in)) : dec_in;
                ld = -expf(a_log_h) * sp;
                if (has_lower_bound != 0u && ld < lower_bound) {
                    ld = lower_bound;
                }
            }
            s_decay = expf(ld);
            if (beta != nullptr) {
                s_beta[0] = beta[b_head_base];
                s_beta[1] = beta[b_head_base + 1u];
                s_beta[2] = beta[b_head_base + 2u];
            } else {
                s_beta[0] = sigmoid_gdp(bf16_to_f32_gdp(beta_logits[b_head_base]));
                s_beta[1] = sigmoid_gdp(bf16_to_f32_gdp(beta_logits[b_head_base + 1u]));
                s_beta[2] = sigmoid_gdp(bf16_to_f32_gdp(beta_logits[b_head_base + 2u]));
            }
        }
        __syncthreads();

        const float dec = s_decay;
        sA.x *= dec; sA.y *= dec; sA.z *= dec; sA.w *= dec;
        sB.x *= dec; sB.y *= dec; sB.z *= dec; sB.w *= dec;

        #pragma unroll
        for (std::uint32_t u = 0u; u < 3u; ++u) {
            const float4 kh = *reinterpret_cast<const float4*>(s_k[u] + d0);
            const float skA = wave32_sum_gdp(sA.x * kh.x + sA.y * kh.y + sA.z * kh.z + sA.w * kh.w);
            const float skB = wave32_sum_gdp(sB.x * kh.x + sB.y * kh.y + sB.z * kh.z + sB.w * kh.w);
            const float bu = s_beta[u];
            const float dA = bu * (s_v[u][wave * 2u] - skA);
            const float dB = bu * (s_v[u][wave * 2u + 1u] - skB);
            sA.x = fmaf(dA, kh.x, sA.x);
            sA.y = fmaf(dA, kh.y, sA.y);
            sA.z = fmaf(dA, kh.z, sA.z);
            sA.w = fmaf(dA, kh.w, sA.w);
            sB.x = fmaf(dB, kh.x, sB.x);
            sB.y = fmaf(dB, kh.y, sB.y);
            sB.z = fmaf(dB, kh.z, sB.z);
            sB.w = fmaf(dB, kh.w, sB.w);
        }

        const float4 qh = *reinterpret_cast<const float4*>(s_q + d0);
        const float outA = wave32_sum_gdp(sA.x * qh.x + sA.y * qh.y + sA.z * qh.z + sA.w * qh.w);
        const float outB = wave32_sum_gdp(sB.x * qh.x + sB.y * qh.y + sB.z * qh.z + sB.w * qh.w);
        if (lane == 0u) {
            output[th * v_head_dim + vi0] = f32_to_bf16_gdp(outA);
            output[th * v_head_dim + vi1] = f32_to_bf16_gdp(outB);
        }
        if (ssm_snapshots != nullptr && t < kGdpSnapshotSlots) {
            float* snap_base = ssm_snapshots + static_cast<std::size_t>(t) * snap_slot_stride;
            *reinterpret_cast<float4*>(snap_base + row0_off + lane * 4u) = sA;
            *reinterpret_cast<float4*>(snap_base + row1_off + lane * 4u) = sB;
        }
        __syncthreads();
    }

    *reinterpret_cast<float4*>(s_row0 + lane * 4u) = sA;
    *reinterpret_cast<float4*>(s_row1 + lane * 4u) = sB;
}

// S3-B Prefill (T >= 32): 3-step expanded (T' = 3T) Chunked WY/UT GDP Prefill
// (C = 16 tokens -> L = 48 expanded steps, strict FP32 chunk accumulation per risk R-2).
constexpr std::uint32_t kWyC = 16u;
constexpr std::uint32_t kWyL = 48u;

__device__ __host__ __forceinline__ std::size_t wy_chunk_head_stride_floats(
    std::uint32_t dk, std::uint32_t dv) {
    return static_cast<std::size_t>(kWyL) * dk +
           static_cast<std::size_t>(kWyL) * dk +
           static_cast<std::size_t>(kWyL) * dv +
           static_cast<std::size_t>(kWyC) * dk +
           static_cast<std::size_t>(kWyC) * kWyL + 16u;
}

__global__ void __launch_bounds__(128) mistral5_gdp_prefill_wy_prep_wmma_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ beta,
    float* __restrict__ wy_workspace,
    std::uint32_t rows,
    std::uint32_t num_heads) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr std::uint32_t kDk = 128u;
    constexpr std::uint32_t kDv = 64u;
    constexpr std::uint32_t kKp = 136u;
    constexpr std::uint32_t kVp = 72u;

    __shared__ __align__(16) _Float16 s_K[kWyL][kKp];
    __shared__ __align__(16) _Float16 s_Q[kWyC][kKp];
    __shared__ __align__(16) _Float16 s_V[kWyL][kVp];
    __shared__ __align__(16) float s_A[kWyL][kWyL];
    __shared__ __align__(16) _Float16 s_A16[kWyL][kWyL];
    __shared__ float s_G[kWyL];
    __shared__ float s_beta[kWyL];
    __shared__ float s_beta_expG[kWyL];
    __shared__ float s_row_scale[kWyL];
    __shared__ float s_wmax[4];
    __shared__ float s_vscale;
    __shared__ float s_wscale;

    const std::uint32_t chunk_id = blockIdx.x;
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;

    const std::uint32_t t0 = chunk_id * kWyC;
    const std::uint32_t c_toks = (rows > t0) ? ((rows - t0 < kWyC) ? (rows - t0) : kWyC) : 0u;
    if (c_toks == 0u) return;
    const std::uint32_t L_act = c_toks * 3u;

    const std::size_t stride = wy_chunk_head_stride_floats(kDk, kDv);
    const std::size_t ch_idx = static_cast<std::size_t>(chunk_id) * num_heads + h;
    std::uint8_t* base_b = reinterpret_cast<std::uint8_t*>(wy_workspace + ch_idx * stride);
    _Float16* W16_out = reinterpret_cast<_Float16*>(base_b);
    _Float16* Kdec16_T_out = reinterpret_cast<_Float16*>(base_b + 12288u);
    _Float16* Qdec16_out = reinterpret_cast<_Float16*>(base_b + 24576u);
    float* U32_out = reinterpret_cast<float*>(base_b + 28672u);
    _Float16* M16_out = reinterpret_cast<_Float16*>(base_b + 40960u);
    float* meta_out = reinterpret_cast<float*>(base_b + 42496u);

    constexpr float kQScale = 0.08838834764831845f;
    constexpr float kL2Eps = 1e-6f;

    for (std::uint32_t i = wave; i < kWyL; i += 4u) {
        const std::uint32_t d0 = lane * 4u;
        if (i < L_act) {
            const std::uint32_t tau = i / 3u;
            const std::uint32_t u = i - tau * 3u;
            const std::size_t th = static_cast<std::size_t>(t0 + tau) * num_heads + h;
            const bf16_t* ku = k + (th * 3u + u) * kDk;
            const float x0 = bf16_to_f32_gdp(ku[d0]);
            const float x1 = bf16_to_f32_gdp(ku[d0 + 1u]);
            const float x2 = bf16_to_f32_gdp(ku[d0 + 2u]);
            const float x3 = bf16_to_f32_gdp(ku[d0 + 3u]);
            const float inv = rsqrtf(wave32_sum_gdp(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) + kL2Eps);
            s_K[i][d0 + 0u] = static_cast<_Float16>(x0 * inv);
            s_K[i][d0 + 1u] = static_cast<_Float16>(x1 * inv);
            s_K[i][d0 + 2u] = static_cast<_Float16>(x2 * inv);
            s_K[i][d0 + 3u] = static_cast<_Float16>(x3 * inv);
        } else {
            s_K[i][d0 + 0u] = static_cast<_Float16>(0.0f);
            s_K[i][d0 + 1u] = static_cast<_Float16>(0.0f);
            s_K[i][d0 + 2u] = static_cast<_Float16>(0.0f);
            s_K[i][d0 + 3u] = static_cast<_Float16>(0.0f);
        }
    }

    for (std::uint32_t tau = wave; tau < kWyC; tau += 4u) {
        const std::uint32_t d0 = lane * 4u;
        if (tau < c_toks) {
            const std::size_t th = static_cast<std::size_t>(t0 + tau) * num_heads + h;
            const bf16_t* qt = q + th * kDk;
            const float x0 = bf16_to_f32_gdp(qt[d0]);
            const float x1 = bf16_to_f32_gdp(qt[d0 + 1u]);
            const float x2 = bf16_to_f32_gdp(qt[d0 + 2u]);
            const float x3 = bf16_to_f32_gdp(qt[d0 + 3u]);
            const float inv = rsqrtf(wave32_sum_gdp(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) + kL2Eps) * kQScale;
            s_Q[tau][d0 + 0u] = static_cast<_Float16>(x0 * inv);
            s_Q[tau][d0 + 1u] = static_cast<_Float16>(x1 * inv);
            s_Q[tau][d0 + 2u] = static_cast<_Float16>(x2 * inv);
            s_Q[tau][d0 + 3u] = static_cast<_Float16>(x3 * inv);
        } else {
            s_Q[tau][d0 + 0u] = static_cast<_Float16>(0.0f);
            s_Q[tau][d0 + 1u] = static_cast<_Float16>(0.0f);
            s_Q[tau][d0 + 2u] = static_cast<_Float16>(0.0f);
            s_Q[tau][d0 + 3u] = static_cast<_Float16>(0.0f);
        }
    }

    float vmax = 0.0f;
    for (std::uint32_t idx = tid; idx < L_act * kDv; idx += 128u) {
        const std::uint32_t i = idx >> 6u;
        const std::uint32_t d = idx & 63u;
        const std::uint32_t tau = i / 3u;
        const std::uint32_t u = i - tau * 3u;
        const std::size_t th = static_cast<std::size_t>(t0 + tau) * num_heads + h;
        const float vv = bf16_to_f32_gdp(v[(th * 3u + u) * kDv + d]);
        vmax = fmaxf(vmax, fabsf(vv));
    }
    vmax = wave32_max_gdp(vmax);
    if (lane == 0u) s_wmax[wave] = vmax;

    if (tid == 0u) {
        float g_acc = 0.0f;
        for (std::uint32_t tau = 0u; tau < c_toks; ++tau) {
            const std::size_t th = static_cast<std::size_t>(t0 + tau) * num_heads + h;
            g_acc += fmaxf(log_decay[th], -104.0f);
            s_G[tau * 3u + 0u] = g_acc;
            s_G[tau * 3u + 1u] = g_acc;
            s_G[tau * 3u + 2u] = g_acc;
            s_beta[tau * 3u + 0u] = beta[th * 3u + 0u];
            s_beta[tau * 3u + 1u] = beta[th * 3u + 1u];
            s_beta[tau * 3u + 2u] = beta[th * 3u + 2u];
        }
        for (std::uint32_t i = L_act; i < kWyL; ++i) {
            s_G[i] = g_acc;
            s_beta[i] = 0.0f;
        }
        meta_out[0] = expf(s_G[L_act - 1u]);
        meta_out[2] = expf(s_G[2]) * (1.0f / 16.0f);
        meta_out[3] = 1.0f / 16.0f;
        for (std::uint32_t i = 0u; i < kWyL; ++i) {
            s_beta_expG[i] = s_beta[i] * expf(s_G[i]);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        const float gvm = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        s_vscale = gvm > 1e-30f ? (gvm * (1.0f / 64.0f)) : 1.0f;
    }
    __syncthreads();

    const float vscale = s_vscale;
    const float inv_vscale = 1.0f / vscale;
    for (std::uint32_t idx = tid; idx < kWyL * kDv; idx += 128u) {
        const std::uint32_t i = idx >> 6u;
        const std::uint32_t d = idx & 63u;
        if (i < L_act) {
            const std::uint32_t tau = i / 3u;
            const std::uint32_t u = i - tau * 3u;
            const std::size_t th = static_cast<std::size_t>(t0 + tau) * num_heads + h;
            const float vv = bf16_to_f32_gdp(v[(th * 3u + u) * kDv + d]);
            s_V[i][d] = static_cast<_Float16>(vv * inv_vscale);
        } else {
            s_V[i][d] = static_cast<_Float16>(0.0f);
        }
    }

    constexpr std::uint32_t kTriI[6] = {0u, 1u, 1u, 2u, 2u, 2u};
    constexpr std::uint32_t kTriJ[6] = {0u, 0u, 1u, 0u, 1u, 2u};
    for (std::uint32_t tb = wave; tb < 6u; tb += 4u) {
        const std::uint32_t ti = kTriI[tb] * 16u;
        const std::uint32_t tj = kTriJ[tb] * 16u;
        float8_t acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
            const std::uint32_t koff = ks * 16u + k_half * 8u;
            const half8_t af = *reinterpret_cast<const half8_t*>(&s_K[ti + lane_lo][koff]);
            const half8_t bf = *reinterpret_cast<const half8_t*>(&s_K[tj + lane_lo][koff]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc);
        }
        const std::uint32_t j = tj + lane_lo;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t i = ti + 8u * k_half + e;
            if (j < i && i < L_act) {
                s_A[i][j] = s_beta[i] * expf(s_G[i] - s_G[j]) * acc[e];
            } else {
                s_A[i][j] = (i == j) ? 1.0f : 0.0f;
            }
        }
    }
    for (std::uint32_t idx = tid; idx < kWyL * kWyL; idx += 128u) {
        const std::uint32_t i = idx / kWyL;
        const std::uint32_t j = idx - i * kWyL;
        if (j > i && (j / 16u) > (i / 16u)) {
            s_A[i][j] = 0.0f;
        }
    }
    __syncthreads();

    for (std::uint32_t i = 1u; i < L_act; ++i) {
        float val = 0.0f;
        if (tid < i) {
            float sum = s_A[i][tid];
            for (std::uint32_t m = tid + 1u; m < i; ++m) {
                sum = fmaf(s_A[i][m], s_A[m][tid], sum);
            }
            val = -sum;
        }
        __syncthreads();
        if (tid < i) {
            s_A[i][tid] = val;
        }
        __syncthreads();
    }

    for (std::uint32_t i = wave; i < kWyL; i += 4u) {
        float amax = 0.0f;
        for (std::uint32_t j = lane; j < kWyL; j += 32u) {
            const float v_aw = (i < L_act && j <= i) ? (s_A[i][j] * s_beta_expG[j]) : 0.0f;
            amax = fmaxf(amax, fabsf(v_aw));
        }
        amax = wave32_max_gdp(amax);
        const bool active_row = (i < L_act) && (amax > 1e-30f);
        const float rsc = active_row ? (amax * (1.0f / 64.0f)) : 1.0f;
        const float inv_rsc = active_row ? (1.0f / rsc) : 0.0f;
        if (lane == 0u) s_row_scale[i] = active_row ? rsc : 0.0f;
        for (std::uint32_t j = lane; j < kWyL; j += 32u) {
            const float v_aw = (active_row && j <= i) ? (s_A[i][j] * s_beta_expG[j]) : 0.0f;
            s_A16[i][j] = static_cast<_Float16>(v_aw * inv_rsc);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        float wmax_r = 0.0f;
        for (std::uint32_t i = 0u; i < L_act; ++i) {
            wmax_r = fmaxf(wmax_r, s_row_scale[i]);
        }
        const float wsc = wmax_r > 1e-30f ? wmax_r : 1.0f;
        s_wscale = wsc;
        meta_out[1] = wsc;
    }
    __syncthreads();

    const float inv_wscale = 1.0f / s_wscale;
    for (std::uint32_t tile = wave; tile < 24u; tile += 4u) {
        const std::uint32_t ti = (tile >> 3u) * 16u;
        const std::uint32_t nd = (tile & 7u) * 16u;
        float8_t acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (ti < L_act) {
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 3u; ++ks) {
                const std::uint32_t j0 = ks * 16u + k_half * 8u;
                const half8_t af = *reinterpret_cast<const half8_t*>(&s_A16[ti + lane_lo][j0]);
                half8_t bf;
                #pragma unroll
                for (std::uint32_t p = 0u; p < 8u; ++p) {
                    bf[p] = s_K[j0 + p][nd + lane_lo];
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc);
            }
        }
        const std::uint32_t d = nd + lane_lo;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t i = ti + 8u * k_half + e;
            const float v_out = (i < L_act) ? (acc[e] * (s_row_scale[i] * inv_wscale)) : 0.0f;
            W16_out[static_cast<std::size_t>(i) * kDk + d] = static_cast<_Float16>(v_out);
        }
    }

    const float g_end = s_G[L_act - 1u];
    if (tid < 96u) {
        const std::uint32_t dl = tid / 6u;
        const std::uint32_t v6 = tid - dl * 6u;
        const std::uint32_t i0 = v6 * 8u;
        float dec8[8];
        #pragma unroll
        for (std::uint32_t p = 0u; p < 8u; ++p) {
            dec8[p] = (i0 + p < L_act) ? expf(g_end - s_G[i0 + p]) : 0.0f;
        }
        for (std::uint32_t d0 = 0u; d0 < kDk; d0 += 16u) {
            const std::uint32_t d = d0 + dl;
            half8_t kv;
            #pragma unroll
            for (std::uint32_t p = 0u; p < 8u; ++p) {
                kv[p] = (i0 + p < L_act)
                    ? static_cast<_Float16>(dec8[p] * static_cast<float>(s_K[i0 + p][d]))
                    : static_cast<_Float16>(0.0f);
            }
            *reinterpret_cast<half8_t*>(Kdec16_T_out + static_cast<std::size_t>(d) * kWyL + i0) = kv;
        }
    }
    const float g_qref = s_G[2];
    for (std::uint32_t tau = 0u; tau < kWyC; ++tau) {
        const float qv = (tau < c_toks)
            ? (expf(s_G[tau * 3u + 2u] - g_qref) * static_cast<float>(s_Q[tau][tid]) * 16.0f)
            : 0.0f;
        Qdec16_out[static_cast<std::size_t>(tau) * kDk + tid] = static_cast<_Float16>(qv);
    }
    __syncthreads();

    for (std::uint32_t i = wave; i < kWyL; i += 4u) {
        float amax = 0.0f;
        for (std::uint32_t j = lane; j < kWyL; j += 32u) {
            const float v_au = (i < L_act && j <= i) ? (s_A[i][j] * s_beta[j]) : 0.0f;
            amax = fmaxf(amax, fabsf(v_au));
        }
        amax = wave32_max_gdp(amax);
        const bool active_u = (i < L_act) && (amax > 1e-30f);
        const float rsc = active_u ? (amax * (1.0f / 64.0f)) : 1.0f;
        const float inv_rsc = active_u ? (1.0f / rsc) : 0.0f;
        if (lane == 0u) s_row_scale[i] = active_u ? rsc : 0.0f;
        for (std::uint32_t j = lane; j < kWyL; j += 32u) {
            const float v_au = (active_u && j <= i) ? (s_A[i][j] * s_beta[j]) : 0.0f;
            s_A16[i][j] = static_cast<_Float16>(v_au * inv_rsc);
        }
    }
    __syncthreads();

    for (std::uint32_t tile = wave; tile < 12u; tile += 4u) {
        const std::uint32_t ti = (tile >> 2u) * 16u;
        const std::uint32_t nd = (tile & 3u) * 16u;
        if (ti >= L_act) continue;
        float8_t acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (std::uint32_t ks = 0u; ks < 3u; ++ks) {
            const std::uint32_t j0 = ks * 16u + k_half * 8u;
            const half8_t af = *reinterpret_cast<const half8_t*>(&s_A16[ti + lane_lo][j0]);
            half8_t bf;
            #pragma unroll
            for (std::uint32_t p = 0u; p < 8u; ++p) {
                bf[p] = s_V[j0 + p][nd + lane_lo];
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc);
        }
        const std::uint32_t d = nd + lane_lo;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t i = ti + 8u * k_half + e;
            if (i < L_act) {
                U32_out[static_cast<std::size_t>(i) * kDv + d] = acc[e] * (s_row_scale[i] * vscale);
            }
        }
    }

    if (wave < 3u) {
        const std::uint32_t tj = wave * 16u;
        float8_t acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
            const std::uint32_t koff = ks * 16u + k_half * 8u;
            const half8_t af = *reinterpret_cast<const half8_t*>(&s_Q[lane_lo][koff]);
            const half8_t bf = *reinterpret_cast<const half8_t*>(&s_K[tj + lane_lo][koff]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc);
        }
        const std::uint32_t j = tj + lane_lo;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t tau = 8u * k_half + e;
            const std::uint32_t q_step = tau * 3u + 2u;
            const float mv = (tau < c_toks && j <= q_step)
                ? (expf(s_G[q_step] - s_G[j]) * acc[e] * 16.0f)
                : 0.0f;
            M16_out[static_cast<std::size_t>(tau) * kWyL + j] = static_cast<_Float16>(mv);
        }
    }
#else
    (void)q; (void)k; (void)v; (void)log_decay; (void)beta;
    (void)wy_workspace; (void)rows; (void)num_heads;
#endif
}

__global__ void __launch_bounds__(128) mistral5_gdp_prefill_wy_scan_wmma_kernel(
    const float* __restrict__ wy_workspace,
    float* __restrict__ ssm_state,
    bf16_t* __restrict__ output,
    std::uint32_t rows,
    std::uint32_t num_chunks,
    std::uint32_t num_heads) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr std::uint32_t kDk = 128u;
    constexpr std::uint32_t kDv = 64u;
    constexpr std::uint32_t kKp = 136u;

    __shared__ __align__(16) _Float16 s_S16[16u][kKp];
    __shared__ __align__(16) _Float16 s_W16[kWyL][kKp];
    __shared__ __align__(16) float s_part[4u][16u][16u];
    __shared__ __align__(16) float s_H[kWyL][16u];
    __shared__ __align__(16) _Float16 s_HT16[16u][kWyL];
    __shared__ __align__(16) _Float16 s_M16[kWyC][kWyL];
    __shared__ float s_wmax[4u];
    __shared__ float s_scale;

    const std::uint32_t h = blockIdx.y;
    const std::uint32_t v_base = blockIdx.x * 16u;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;
    const std::uint32_t k_wave_base = wave * 32u;

    float8_t S_tile[2];
    #pragma unroll
    for (std::uint32_t kt = 0u; kt < 2u; ++kt) {
        const std::uint32_t col = k_wave_base + kt * 16u + lane_lo;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t vi = v_base + 8u * k_half + e;
            S_tile[kt][e] = ssm_state[(static_cast<std::size_t>(h) * kDv + vi) * kDk + col];
        }
    }

    const std::size_t stride = wy_chunk_head_stride_floats(kDk, kDv);
    const std::uint32_t vec_col = (tid & 15u) * 8u;
    const std::uint32_t vec_row = tid >> 4u;

    for (std::uint32_t c = 0u; c < num_chunks; ++c) {
        const std::uint32_t t0 = c * kWyC;
        const std::uint32_t c_toks = (rows - t0 < kWyC) ? (rows - t0) : kWyC;
        const std::uint32_t L_act = c_toks * 3u;
        const std::uint8_t* base_b = reinterpret_cast<const std::uint8_t*>(
            wy_workspace + (static_cast<std::size_t>(c) * num_heads + h) * stride);
        const _Float16* W16_in = reinterpret_cast<const _Float16*>(base_b);
        const _Float16* Kdec16_T_in = reinterpret_cast<const _Float16*>(base_b + 12288u);
        const _Float16* Qdec16_in = reinterpret_cast<const _Float16*>(base_b + 24576u);
        const float* U32_in = reinterpret_cast<const float*>(base_b + 28672u);
        const _Float16* M16_in = reinterpret_cast<const _Float16*>(base_b + 40960u);
        const float* meta_in = reinterpret_cast<const float*>(base_b + 42496u);
        const float chunk_decay = meta_in[0];
        const float w_scale = meta_in[1];
        const float q_scale = meta_in[2];
        const float m_scale = meta_in[3];

        float smax = 0.0f;
        #pragma unroll
        for (std::uint32_t kt = 0u; kt < 2u; ++kt) {
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                smax = fmaxf(smax, fabsf(S_tile[kt][e]));
            }
        }
        smax = wave32_max_gdp(smax);
        if (lane == 0u) s_wmax[wave] = smax;

        #pragma unroll
        for (std::uint32_t step = 0u; step < 6u; ++step) {
            const std::uint32_t r = step * 8u + vec_row;
            *reinterpret_cast<uint4*>(&s_W16[r][vec_col]) =
                *reinterpret_cast<const uint4*>(W16_in + static_cast<std::size_t>(r) * kDk + vec_col);
        }
        __syncthreads();

        if (tid == 0u) {
            const float gm = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
            s_scale = gm > 1e-30f ? (gm * (1.0f / 64.0f)) : 1.0f;
        }
        __syncthreads();

        const float s_sc = s_scale;
        const float inv_s = 1.0f / s_sc;
        #pragma unroll
        for (std::uint32_t kt = 0u; kt < 2u; ++kt) {
            const std::uint32_t col = k_wave_base + kt * 16u + lane_lo;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                s_S16[8u * k_half + e][col] = static_cast<_Float16>(S_tile[kt][e] * inv_s);
            }
        }
        __syncthreads();

        const float ws_mul = w_scale * s_sc;
        float hmax = 0.0f;
        #pragma unroll
        for (std::uint32_t ti = 0u; ti < 3u; ++ti) {
            float8_t acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (std::uint32_t kt = 0u; kt < 2u; ++kt) {
                const std::uint32_t koff = k_wave_base + kt * 16u + k_half * 8u;
                const half8_t af = *reinterpret_cast<const half8_t*>(&s_W16[ti * 16u + lane_lo][koff]);
                const half8_t bf = *reinterpret_cast<const half8_t*>(&s_S16[lane_lo][koff]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc);
            }
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                s_part[wave][8u * k_half + e][lane_lo] = acc[e];
            }
            __syncthreads();
            #pragma unroll
            for (std::uint32_t p = 0u; p < 2u; ++p) {
                const std::uint32_t idx = p * 128u + tid;
                const std::uint32_t r = idx >> 4u;
                const std::uint32_t vl = idx & 15u;
                const std::uint32_t i = ti * 16u + r;
                float hv = 0.0f;
                if (i < L_act) {
                    const float ws = (s_part[0][r][vl] + s_part[1][r][vl] +
                                      s_part[2][r][vl] + s_part[3][r][vl]) * ws_mul;
                    hv = U32_in[static_cast<std::size_t>(i) * kDv + v_base + vl] - ws;
                }
                s_H[i][vl] = hv;
                hmax = fmaxf(hmax, fabsf(hv));
            }
            if (ti < 2u) __syncthreads();
        }

        hmax = wave32_max_gdp(hmax);
        if (lane == 0u) s_wmax[wave] = hmax;

        #pragma unroll
        for (std::uint32_t step = 0u; step < 2u; ++step) {
            const std::uint32_t tau = step * 8u + vec_row;
            *reinterpret_cast<uint4*>(&s_W16[tau][vec_col]) =
                *reinterpret_cast<const uint4*>(Qdec16_in + static_cast<std::size_t>(tau) * kDk + vec_col);
        }
        if (tid < 96u) {
            const std::uint32_t tau = tid / 6u;
            const std::uint32_t v6 = tid - tau * 6u;
            *reinterpret_cast<uint4*>(&s_M16[tau][v6 * 8u]) =
                *reinterpret_cast<const uint4*>(M16_in + static_cast<std::size_t>(tau) * kWyL + v6 * 8u);
        }
        __syncthreads();

        if (tid == 0u) {
            const float ghm = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
            s_scale = ghm > 1e-30f ? (ghm * (1.0f / 64.0f)) : 1.0f;
        }
        __syncthreads();

        const float h_sc = s_scale;
        const float inv_h = 1.0f / h_sc;
        for (std::uint32_t idx = tid; idx < kWyL * 16u; idx += 128u) {
            const std::uint32_t i = idx >> 4u;
            const std::uint32_t vl = idx & 15u;
            s_HT16[vl][i] = static_cast<_Float16>(s_H[i][vl] * inv_h);
        }
        __syncthreads();

        const float qs_mul = q_scale * s_sc;
        const float hm_mul = h_sc * m_scale;
        {
            float8_t qacc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (std::uint32_t kt = 0u; kt < 2u; ++kt) {
                const std::uint32_t koff = k_wave_base + kt * 16u + k_half * 8u;
                const half8_t af = *reinterpret_cast<const half8_t*>(&s_W16[lane_lo][koff]);
                const half8_t bf = *reinterpret_cast<const half8_t*>(&s_S16[lane_lo][koff]);
                qacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, qacc);
            }
            float8_t macc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (wave < 3u) {
                const std::uint32_t j0 = wave * 16u + k_half * 8u;
                const half8_t af = *reinterpret_cast<const half8_t*>(&s_M16[lane_lo][j0]);
                const half8_t bf = *reinterpret_cast<const half8_t*>(&s_HT16[lane_lo][j0]);
                macc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, macc);
            }
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                s_part[wave][8u * k_half + e][lane_lo] =
                    fmaf(macc[e], hm_mul, qacc[e] * qs_mul);
            }
        }
        __syncthreads();

        #pragma unroll
        for (std::uint32_t p = 0u; p < 2u; ++p) {
            const std::uint32_t idx = p * 128u + tid;
            const std::uint32_t tau = idx >> 4u;
            const std::uint32_t vl = idx & 15u;
            if (tau < c_toks) {
                const float out_v = s_part[0][tau][vl] + s_part[1][tau][vl] +
                                    s_part[2][tau][vl] + s_part[3][tau][vl];
                const std::size_t th = static_cast<std::size_t>(t0 + tau) * num_heads + h;
                output[th * kDv + v_base + vl] = f32_to_bf16_gdp(out_v);
            }
        }

        #pragma unroll
        for (std::uint32_t kt = 0u; kt < 2u; ++kt) {
            float8_t dacc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const std::uint32_t col = k_wave_base + kt * 16u + lane_lo;
            const _Float16* krow = Kdec16_T_in + static_cast<std::size_t>(col) * kWyL;
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 3u; ++ks) {
                const std::uint32_t j0 = ks * 16u + k_half * 8u;
                const half8_t af = *reinterpret_cast<const half8_t*>(&s_HT16[lane_lo][j0]);
                const half8_t bf = *reinterpret_cast<const half8_t*>(krow + j0);
                dacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, dacc);
            }
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                S_tile[kt][e] = fmaf(dacc[e], h_sc, S_tile[kt][e] * chunk_decay);
            }
        }
        if (c + 1u < num_chunks) __syncthreads();
    }

    #pragma unroll
    for (std::uint32_t kt = 0u; kt < 2u; ++kt) {
        const std::uint32_t col = k_wave_base + kt * 16u + lane_lo;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t vi = v_base + 8u * k_half + e;
            ssm_state[(static_cast<std::size_t>(h) * kDv + vi) * kDk + col] = S_tile[kt][e];
        }
    }
#else
    (void)wy_workspace; (void)ssm_state; (void)output;
    (void)rows; (void)num_chunks; (void)num_heads;
#endif
}

__global__ void __launch_bounds__(128) mistral5_gdp_prefill_wy_prep_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ beta,
    float* __restrict__ wy_workspace,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t dk,
    std::uint32_t dv) {
    __shared__ float s_K[kWyL][128];
    __shared__ float s_Q[kWyC][128];
    __shared__ float s_A[kWyL][kWyL];
    __shared__ float s_G[kWyL];
    __shared__ float s_beta[kWyL];
    __shared__ float s_beta_expG[kWyL];

    const std::uint32_t chunk_id = blockIdx.x;
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const std::uint32_t t0 = chunk_id * kWyC;
    const std::uint32_t c_toks = (rows > t0) ? ((rows - t0 < kWyC) ? (rows - t0) : kWyC) : 0u;
    if (c_toks == 0u) return;
    const std::uint32_t L_act = c_toks * 3u;

    const std::size_t stride = wy_chunk_head_stride_floats(dk, dv);
    const std::size_t ch_idx = static_cast<std::size_t>(chunk_id) * num_heads + h;
    float* base = wy_workspace + ch_idx * stride;
    float* W_out = base;
    float* Kdec_out = W_out + static_cast<std::size_t>(kWyL) * dk;
    float* U_out = Kdec_out + static_cast<std::size_t>(kWyL) * dk;
    float* Qdec_out = U_out + static_cast<std::size_t>(kWyL) * dv;
    float* M_out = Qdec_out + static_cast<std::size_t>(kWyC) * dk;
    float* meta_out = M_out + static_cast<std::size_t>(kWyC) * kWyL;

    const float q_scale = rsqrtf(static_cast<float>(dk));
    constexpr float kL2Eps = 1e-6f;

    // 1. Load & L2-normalize expanded keys into s_K[0..L_act-1][0..dk-1]
    for (std::uint32_t i = wave; i < L_act; i += 4u) {
        const std::uint32_t tau = i / 3u;
        const std::uint32_t u = i - tau * 3u;
        const std::size_t th = static_cast<std::size_t>(t0 + tau) * num_heads + h;
        const bf16_t* ku = k + (th * 3u + u) * dk;
        float sq = 0.0f;
        for (std::uint32_t d = lane; d < dk; d += 32u) {
            const float kv = bf16_to_f32_gdp(ku[d]);
            s_K[i][d] = kv;
            sq += kv * kv;
        }
        const float inv = rsqrtf(wave32_sum_gdp(sq) + kL2Eps);
        for (std::uint32_t d = lane; d < dk; d += 32u) {
            s_K[i][d] *= inv;
        }
    }

    // 2. Load & L2-normalize queries into s_Q[0..c_toks-1][0..dk-1]
    for (std::uint32_t tau = wave; tau < c_toks; tau += 4u) {
        const std::size_t th = static_cast<std::size_t>(t0 + tau) * num_heads + h;
        const bf16_t* qt = q + th * dk;
        float sq = 0.0f;
        for (std::uint32_t d = lane; d < dk; d += 32u) {
            const float qv = bf16_to_f32_gdp(qt[d]);
            s_Q[tau][d] = qv;
            sq += qv * qv;
        }
        const float inv = rsqrtf(wave32_sum_gdp(sq) + kL2Eps) * q_scale;
        for (std::uint32_t d = lane; d < dk; d += 32u) {
            s_Q[tau][d] *= inv;
        }
    }

    // 3. Cumulative log-decay G_i and beta_i (strict FP32)
    if (tid == 0u) {
        float g_acc = 0.0f;
        for (std::uint32_t tau = 0u; tau < c_toks; ++tau) {
            const std::size_t th = static_cast<std::size_t>(t0 + tau) * num_heads + h;
            g_acc += fmaxf(log_decay[th], -104.0f);
            s_G[tau * 3u + 0u] = g_acc;
            s_G[tau * 3u + 1u] = g_acc;
            s_G[tau * 3u + 2u] = g_acc;
            s_beta[tau * 3u + 0u] = beta[th * 3u + 0u];
            s_beta[tau * 3u + 1u] = beta[th * 3u + 1u];
            s_beta[tau * 3u + 2u] = beta[th * 3u + 2u];
        }
        meta_out[0] = expf(s_G[L_act - 1u]);
        for (std::uint32_t i = 0u; i < L_act; ++i) {
            s_beta_expG[i] = s_beta[i] * expf(s_G[i]);
        }
    }
    __syncthreads();

    // 4. Build strictly lower-triangular T[i][j] = beta[i] * exp(G[i] - G[j]) * (K[i] . K[j])
    for (std::uint32_t idx = wave; idx < L_act * L_act; idx += 4u) {
        const std::uint32_t i = idx / L_act;
        const std::uint32_t j = idx - i * L_act;
        if (j < i) {
            float dot = 0.0f;
            for (std::uint32_t d = lane; d < dk; d += 32u) {
                dot = fmaf(s_K[i][d], s_K[j][d], dot);
            }
            dot = wave32_sum_gdp(dot);
            if (lane == 0u) {
                s_A[i][j] = s_beta[i] * expf(s_G[i] - s_G[j]) * dot;
            }
        } else if (lane == 0u) {
            s_A[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    // 5. Exact FP32 in-place unit-lower-triangular inversion: A = (I + T)^{-1}
    for (std::uint32_t i = 1u; i < L_act; ++i) {
        float val = 0.0f;
        if (tid < i) {
            float sum = s_A[i][tid];
            for (std::uint32_t m = tid + 1u; m < i; ++m) {
                sum = fmaf(s_A[i][m], s_A[m][tid], sum);
            }
            val = -sum;
        }
        __syncthreads();
        if (tid < i) {
            s_A[i][tid] = val;
        }
        __syncthreads();
    }

    // 6. Compute W = A * diag(beta * exp(G)) * K, K_dec, and Q_dec in strict FP32
    const float g_end = s_G[L_act - 1u];
    if (tid < dk) {
        for (std::uint32_t i = 0u; i < L_act; ++i) {
            float w_acc = 0.0f;
            for (std::uint32_t j = 0u; j <= i; ++j) {
                w_acc = fmaf(s_A[i][j] * s_beta_expG[j], s_K[j][tid], w_acc);
            }
            W_out[static_cast<std::size_t>(i) * dk + tid] = w_acc;
            Kdec_out[static_cast<std::size_t>(i) * dk + tid] = expf(g_end - s_G[i]) * s_K[i][tid];
        }
        for (std::uint32_t tau = 0u; tau < c_toks; ++tau) {
            Qdec_out[static_cast<std::size_t>(tau) * dk + tid] = expf(s_G[tau * 3u + 2u]) * s_Q[tau][tid];
        }
    }

    // 7. Compute U = A * diag(beta) * V in strict FP32
    for (std::uint32_t d = tid; d < dv; d += 128u) {
        for (std::uint32_t i = 0u; i < L_act; ++i) {
            float u_acc = 0.0f;
            for (std::uint32_t j = 0u; j <= i; ++j) {
                const std::uint32_t tau_j = j / 3u;
                const std::uint32_t u_j = j - tau_j * 3u;
                const std::size_t th_j = static_cast<std::size_t>(t0 + tau_j) * num_heads + h;
                const float vj = bf16_to_f32_gdp(v[(th_j * 3u + u_j) * dv + d]);
                u_acc = fmaf(s_A[i][j] * s_beta[j], vj, u_acc);
            }
            U_out[static_cast<std::size_t>(i) * dv + d] = u_acc;
        }
    }

    // 8. Compute intra-chunk causal attention matrix M[tau, j] for j <= 3*tau + 2
    for (std::uint32_t idx = wave; idx < c_toks * L_act; idx += 4u) {
        const std::uint32_t tau = idx / L_act;
        const std::uint32_t j = idx - tau * L_act;
        const std::uint32_t q_step = tau * 3u + 2u;
        if (j <= q_step) {
            float dot = 0.0f;
            for (std::uint32_t d = lane; d < dk; d += 32u) {
                dot = fmaf(s_Q[tau][d], s_K[j][d], dot);
            }
            dot = wave32_sum_gdp(dot);
            if (lane == 0u) {
                M_out[static_cast<std::size_t>(tau) * kWyL + j] = expf(s_G[q_step] - s_G[j]) * dot;
            }
        } else if (lane == 0u) {
            M_out[static_cast<std::size_t>(tau) * kWyL + j] = 0.0f;
        }
    }
}

__global__ void __launch_bounds__(128) mistral5_gdp_prefill_wy_scan_kernel(
    const float* __restrict__ wy_workspace,
    float* __restrict__ ssm_state,
    bf16_t* __restrict__ output,
    std::uint32_t rows,
    std::uint32_t num_chunks,
    std::uint32_t num_heads,
    std::uint32_t dk,
    std::uint32_t dv) {
    __shared__ float s_H[kWyL][8];
    __shared__ float s_O[kWyC][8];

    const std::uint32_t h = blockIdx.y;
    const std::uint32_t v_base = blockIdx.x * 8u;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t vi0 = v_base + wave * 2u;
    const std::uint32_t vi1 = vi0 + 1u;
    const bool valid0 = (vi0 < dv);
    const bool valid1 = (vi1 < dv);

    float* s_row0 = valid0 ? (ssm_state + (static_cast<std::size_t>(h) * dv + vi0) * dk) : nullptr;
    float* s_row1 = valid1 ? (ssm_state + (static_cast<std::size_t>(h) * dv + vi1) * dk) : nullptr;

    const std::uint32_t k0 = lane;
    const std::uint32_t k1 = lane + 32u;
    const std::uint32_t k2 = lane + 64u;
    const std::uint32_t k3 = lane + 96u;
    float sA0 = (valid0 && k0 < dk) ? s_row0[k0] : 0.0f;
    float sA1 = (valid0 && k1 < dk) ? s_row0[k1] : 0.0f;
    float sA2 = (valid0 && k2 < dk) ? s_row0[k2] : 0.0f;
    float sA3 = (valid0 && k3 < dk) ? s_row0[k3] : 0.0f;
    float sB0 = (valid1 && k0 < dk) ? s_row1[k0] : 0.0f;
    float sB1 = (valid1 && k1 < dk) ? s_row1[k1] : 0.0f;
    float sB2 = (valid1 && k2 < dk) ? s_row1[k2] : 0.0f;
    float sB3 = (valid1 && k3 < dk) ? s_row1[k3] : 0.0f;

    const std::size_t stride = wy_chunk_head_stride_floats(dk, dv);

    for (std::uint32_t c = 0u; c < num_chunks; ++c) {
        const std::uint32_t t0 = c * kWyC;
        const std::uint32_t c_toks = (rows - t0 < kWyC) ? (rows - t0) : kWyC;
        const std::uint32_t L_act = c_toks * 3u;
        const float* base = wy_workspace + (static_cast<std::size_t>(c) * num_heads + h) * stride;
        const float* W_in = base;
        const float* Kdec_in = W_in + static_cast<std::size_t>(kWyL) * dk;
        const float* U_in = Kdec_in + static_cast<std::size_t>(kWyL) * dk;
        const float* Qdec_in = U_in + static_cast<std::size_t>(kWyL) * dv;
        const float* M_in = Qdec_in + static_cast<std::size_t>(kWyC) * dk;
        const float chunk_decay = M_in[static_cast<std::size_t>(kWyC) * kWyL];

        // 1. H_tile = U_tile - W * S_tile^T
        for (std::uint32_t i = 0u; i < L_act; ++i) {
            const float* wi = W_in + static_cast<std::size_t>(i) * dk;
            const float w0 = k0 < dk ? wi[k0] : 0.0f;
            const float w1 = k1 < dk ? wi[k1] : 0.0f;
            const float w2 = k2 < dk ? wi[k2] : 0.0f;
            const float w3 = k3 < dk ? wi[k3] : 0.0f;
            const float wsA = wave32_sum_gdp(sA0 * w0 + sA1 * w1 + sA2 * w2 + sA3 * w3);
            const float wsB = wave32_sum_gdp(sB0 * w0 + sB1 * w1 + sB2 * w2 + sB3 * w3);
            if (lane == 0u) {
                s_H[i][wave * 2u] = valid0 ? (U_in[static_cast<std::size_t>(i) * dv + vi0] - wsA) : 0.0f;
                s_H[i][wave * 2u + 1u] = valid1 ? (U_in[static_cast<std::size_t>(i) * dv + vi1] - wsB) : 0.0f;
            }
        }

        // 2. Inter-chunk O_inter = Q_dec * S_tile^T
        for (std::uint32_t tau = 0u; tau < c_toks; ++tau) {
            const float* qi = Qdec_in + static_cast<std::size_t>(tau) * dk;
            const float q0 = k0 < dk ? qi[k0] : 0.0f;
            const float q1 = k1 < dk ? qi[k1] : 0.0f;
            const float q2 = k2 < dk ? qi[k2] : 0.0f;
            const float q3 = k3 < dk ? qi[k3] : 0.0f;
            const float qsA = wave32_sum_gdp(sA0 * q0 + sA1 * q1 + sA2 * q2 + sA3 * q3);
            const float qsB = wave32_sum_gdp(sB0 * q0 + sB1 * q1 + sB2 * q2 + sB3 * q3);
            if (lane == 0u) {
                s_O[tau][wave * 2u] = qsA;
                s_O[tau][wave * 2u + 1u] = qsB;
            }
        }
        __syncthreads();

        // 3. Final chunk readout O = O_inter + M * H_tile (128 threads = 16 toks x 8 V-rows)
        {
            const std::uint32_t tau = tid >> 3u;
            const std::uint32_t vl = tid & 7u;
            const std::uint32_t vi = v_base + vl;
            if (tau < c_toks && vi < dv) {
                float acc = s_O[tau][vl];
                const std::uint32_t q_step = tau * 3u + 2u;
                const float* m_row = M_in + static_cast<std::size_t>(tau) * kWyL;
                for (std::uint32_t j = 0u; j <= q_step; ++j) {
                    acc = fmaf(m_row[j], s_H[j][vl], acc);
                }
                const std::size_t th = static_cast<std::size_t>(t0 + tau) * num_heads + h;
                output[th * dv + vi] = f32_to_bf16_gdp(acc);
            }
        }

        // 4. Chunk state update: S_tile <- chunk_decay * S_tile + H_tile^T * K_dec
        sA0 *= chunk_decay; sA1 *= chunk_decay; sA2 *= chunk_decay; sA3 *= chunk_decay;
        sB0 *= chunk_decay; sB1 *= chunk_decay; sB2 *= chunk_decay; sB3 *= chunk_decay;
        for (std::uint32_t j = 0u; j < L_act; ++j) {
            const float* kj = Kdec_in + static_cast<std::size_t>(j) * dk;
            const float k0v = k0 < dk ? kj[k0] : 0.0f;
            const float k1v = k1 < dk ? kj[k1] : 0.0f;
            const float k2v = k2 < dk ? kj[k2] : 0.0f;
            const float k3v = k3 < dk ? kj[k3] : 0.0f;
            const float hA = s_H[j][wave * 2u];
            const float hB = s_H[j][wave * 2u + 1u];
            sA0 = fmaf(hA, k0v, sA0);
            sA1 = fmaf(hA, k1v, sA1);
            sA2 = fmaf(hA, k2v, sA2);
            sA3 = fmaf(hA, k3v, sA3);
            sB0 = fmaf(hB, k0v, sB0);
            sB1 = fmaf(hB, k1v, sB1);
            sB2 = fmaf(hB, k2v, sB2);
            sB3 = fmaf(hB, k3v, sB3);
        }
        __syncthreads();
    }

    if (valid0) {
        if (k0 < dk) s_row0[k0] = sA0;
        if (k1 < dk) s_row0[k1] = sA1;
        if (k2 < dk) s_row0[k2] = sA2;
        if (k3 < dk) s_row0[k3] = sA3;
    }
    if (valid1) {
        if (k0 < dk) s_row1[k0] = sB0;
        if (k1 < dk) s_row1[k1] = sB1;
        if (k2 < dk) s_row1[k2] = sB2;
        if (k3 < dk) s_row1[k3] = sB3;
    }
}

__global__ void __launch_bounds__(32) mistral5_gdp_recurrence_generic_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ beta,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    bf16_t* __restrict__ output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder) {
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t vi = blockIdx.x;
    const std::uint32_t lane = threadIdx.x;
    const std::size_t row_off = (static_cast<std::size_t>(h) * v_head_dim + vi) * qk_head_dim;
    const std::size_t snap_slot_stride =
        static_cast<std::size_t>(num_heads) * v_head_dim * qk_head_dim;
    float* s_row = ssm_state + row_off;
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
        if (ssm_snapshots != nullptr && t < kGdpSnapshotSlots) {
            float* snap_row = ssm_snapshots + static_cast<std::size_t>(t) * snap_slot_stride + row_off;
            for (std::uint32_t ki = lane; ki < qk_head_dim; ki += 32u) {
                snap_row[ki] = s_row[ki];
            }
        }
    }
}

__global__ void __launch_bounds__(256) mistral5_gdp_commit_snapshot_f32_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    std::size_t elems) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < elems) {
        dst[idx] = src[idx];
    }
}

__global__ void __launch_bounds__(256) mistral5_gdp_commit_snapshot_bf16_kernel(
    const bf16_t* __restrict__ src,
    bf16_t* __restrict__ dst,
    std::size_t elems) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < elems) {
        dst[idx] = src[idx];
    }
}

constexpr std::uint32_t kGdpRingSize = kGdpSnapshotSlots + 1u;

template <typename T>
__device__ __forceinline__ T* gdp_ring_slot_ptr(
    T* states_base,
    T* snaps_base,
    std::uint32_t slot,
    std::size_t slot_stride,
    std::uint32_t ring_idx) {
    if (ring_idx == 0u || snaps_base == nullptr) {
        return states_base + static_cast<std::size_t>(slot) * slot_stride;
    }
    return snaps_base + (static_cast<std::size_t>(slot) * kGdpSnapshotSlots + (ring_idx - 1u)) * slot_stride;
}

__global__ void __launch_bounds__(256) mistral5_gdp_conv1d_silu_k4_batched_kernel(
    const bf16_t* __restrict__ input,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ conv_state,
    bf16_t* __restrict__ conv_snapshots,
    bf16_t* __restrict__ output,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    std::size_t conv_slot_stride,
    std::uint32_t channels,
    std::uint32_t record_snapshots) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const std::uint32_t lane_idx = blockIdx.y;
    const std::uint32_t slot = batch_desc->lane_slot[lane_idx];
    const std::uint32_t r_start = batch_desc->lane_row_start[lane_idx];
    const std::uint32_t r_count = batch_desc->lane_row_count[lane_idx];
    const std::uint32_t ring_in = batch_desc->lane_gdp_ring_idx[lane_idx] % kGdpRingSize;
    const bool use_ring_snap = (record_snapshots != 0u && conv_snapshots != nullptr);

    const bf16_t* w = weight + static_cast<std::size_t>(c) * 4u;
    const float w0 = bf16_to_f32_gdp(w[0]);
    const float w1 = bf16_to_f32_gdp(w[1]);
    const float w2 = bf16_to_f32_gdp(w[2]);
    const float w3 = bf16_to_f32_gdp(w[3]);

    bf16_t* st = gdp_ring_slot_ptr(conv_state, conv_snapshots, slot, conv_slot_stride, ring_in) +
                 static_cast<std::size_t>(c) * 3u;
    float h0 = bf16_to_f32_gdp(st[0]);
    float h1 = bf16_to_f32_gdp(st[1]);
    float h2 = bf16_to_f32_gdp(st[2]);

    for (std::uint32_t t = 0u; t < r_count; ++t) {
        const std::uint32_t row = r_start + t;
        const float x = bf16_to_f32_gdp(input[static_cast<std::size_t>(row) * channels + c]);
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        output[static_cast<std::size_t>(row) * channels + c] = f32_to_bf16_gdp(silu_gdp(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (use_ring_snap && t < kGdpSnapshotSlots) {
            const std::uint32_t ring_out = (ring_in + 1u + t) % kGdpRingSize;
            bf16_t* dst = gdp_ring_slot_ptr(conv_state, conv_snapshots, slot, conv_slot_stride, ring_out) +
                          static_cast<std::size_t>(c) * 3u;
            dst[0] = f32_to_bf16_gdp(h0);
            dst[1] = f32_to_bf16_gdp(h1);
            dst[2] = f32_to_bf16_gdp(h2);
        }
    }

    if (!use_ring_snap) {
        st[0] = f32_to_bf16_gdp(h0);
        st[1] = f32_to_bf16_gdp(h1);
        st[2] = f32_to_bf16_gdp(h2);
    }
}

__global__ void __launch_bounds__(256) mistral5_gdp_conv1d_silu_generic_batched_kernel(
    const bf16_t* __restrict__ input,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ conv_state,
    bf16_t* __restrict__ conv_snapshots,
    bf16_t* __restrict__ output,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    std::size_t conv_slot_stride,
    std::uint32_t channels,
    std::uint32_t kernel_size,
    std::uint32_t record_snapshots) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const std::uint32_t lane_idx = blockIdx.y;
    const std::uint32_t slot = batch_desc->lane_slot[lane_idx];
    const std::uint32_t r_start = batch_desc->lane_row_start[lane_idx];
    const std::uint32_t r_count = batch_desc->lane_row_count[lane_idx];
    const std::uint32_t ring_in = batch_desc->lane_gdp_ring_idx[lane_idx] % kGdpRingSize;
    const bool use_ring_snap = (record_snapshots != 0u && conv_snapshots != nullptr);

    const std::uint32_t hist = kernel_size > 1u ? (kernel_size - 1u) : 0u;
    const std::uint32_t hist_stride = hist > 0u ? hist : 1u;
    const bf16_t* w = weight + static_cast<std::size_t>(c) * kernel_size;
    bf16_t* cur_st = gdp_ring_slot_ptr(conv_state, conv_snapshots, slot, conv_slot_stride, ring_in) +
                     static_cast<std::size_t>(c) * hist_stride;

    for (std::uint32_t t = 0u; t < r_count; ++t) {
        const std::uint32_t row = r_start + t;
        const float x = bf16_to_f32_gdp(input[static_cast<std::size_t>(row) * channels + c]);
        float y = bf16_to_f32_gdp(w[kernel_size - 1u]) * x;
        for (std::uint32_t j = 0u; j < hist; ++j) {
            y += bf16_to_f32_gdp(w[j]) * bf16_to_f32_gdp(cur_st[j]);
        }
        output[static_cast<std::size_t>(row) * channels + c] = f32_to_bf16_gdp(silu_gdp(y));
        bf16_t* dst = cur_st;
        if (use_ring_snap && t < kGdpSnapshotSlots) {
            const std::uint32_t ring_out = (ring_in + 1u + t) % kGdpRingSize;
            dst = gdp_ring_slot_ptr(conv_state, conv_snapshots, slot, conv_slot_stride, ring_out) +
                  static_cast<std::size_t>(c) * hist_stride;
        }
        if (hist > 0u) {
            for (std::uint32_t j = 0u; j + 1u < hist; ++j) {
                dst[j] = cur_st[j + 1u];
            }
            dst[hist - 1u] = f32_to_bf16_gdp(x);
        }
        cur_st = dst;
    }
}

__global__ void __launch_bounds__(128) mistral5_gdp_decode_wave32_nh3_k128_batched_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ beta,
    const bf16_t* __restrict__ decay_logits,
    const bf16_t* __restrict__ beta_logits,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    std::uint32_t has_lower_bound,
    float lower_bound,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    bf16_t* __restrict__ output,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    std::size_t ssm_slot_stride,
    std::uint32_t num_heads,
    std::uint32_t v_head_dim,
    std::uint32_t record_snapshots) {
    __shared__ float s_k[3][128];
    __shared__ float s_q[128];
    __shared__ float s_v[3][8];
    __shared__ float s_beta[3];
    __shared__ float s_decay;

    const std::uint32_t h = blockIdx.y;
    const std::uint32_t v_base = blockIdx.x * 8u;
    const std::uint32_t lane_idx = blockIdx.z;
    const std::uint32_t slot = batch_desc->lane_slot[lane_idx];
    const std::uint32_t r_start = batch_desc->lane_row_start[lane_idx];
    const std::uint32_t r_count = batch_desc->lane_row_count[lane_idx];
    const std::uint32_t ring_in = batch_desc->lane_gdp_ring_idx[lane_idx] % kGdpRingSize;
    const bool use_ring_snap = (record_snapshots != 0u && ssm_snapshots != nullptr);

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t vi0 = v_base + wave * 2u;
    const std::uint32_t vi1 = vi0 + 1u;

    const std::size_t row0_off = (static_cast<std::size_t>(h) * v_head_dim + vi0) * 128u;
    const std::size_t row1_off = (static_cast<std::size_t>(h) * v_head_dim + vi1) * 128u;
    float* slot_ssm = gdp_ring_slot_ptr(ssm_state, ssm_snapshots, slot, ssm_slot_stride, ring_in);
    float* s_row0 = slot_ssm + row0_off;
    float* s_row1 = slot_ssm + row1_off;

    float4 sA = *reinterpret_cast<const float4*>(s_row0 + lane * 4u);
    float4 sB = *reinterpret_cast<const float4*>(s_row1 + lane * 4u);

    constexpr float kQScale = 0.08838834764831845f;
    constexpr float kL2Eps = 1e-6f;
    const float a_log_h = (log_decay == nullptr) ? a_log[h] : 0.0f;
    const float dt_bias_h = (log_decay == nullptr) ? dt_bias[h] : 0.0f;

    for (std::uint32_t t = 0u; t < r_count; ++t) {
        const std::uint32_t row = r_start + t;
        const std::size_t th = static_cast<std::size_t>(row) * num_heads + h;
        const std::size_t k_head_base = th * 3u * 128u;
        const std::size_t v_head_base = th * 3u * v_head_dim;
        const std::size_t b_head_base = th * 3u;

        const bf16_t* src_vec = (wave < 3u)
            ? (k + k_head_base + static_cast<std::size_t>(wave) * 128u)
            : (q + th * 128u);
        const std::uint32_t d0 = lane * 4u;
        const float x0 = bf16_to_f32_gdp(src_vec[d0]);
        const float x1 = bf16_to_f32_gdp(src_vec[d0 + 1u]);
        const float x2 = bf16_to_f32_gdp(src_vec[d0 + 2u]);
        const float x3 = bf16_to_f32_gdp(src_vec[d0 + 3u]);
        const float nsq = wave32_sum_gdp(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
        const float inv_n = rsqrtf(nsq + kL2Eps) * (wave < 3u ? 1.0f : kQScale);
        float* dst_lds = (wave < 3u) ? s_k[wave] : s_q;
        dst_lds[d0] = x0 * inv_n;
        dst_lds[d0 + 1u] = x1 * inv_n;
        dst_lds[d0 + 2u] = x2 * inv_n;
        dst_lds[d0 + 3u] = x3 * inv_n;

        if (tid < 24u) {
            const std::uint32_t u = tid >> 3u;
            const std::uint32_t vl = tid & 7u;
            s_v[u][vl] = bf16_to_f32_gdp(v[v_head_base + static_cast<std::size_t>(u) * v_head_dim + v_base + vl]);
        }
        if (tid == 0u) {
            float ld = 0.0f;
            if (log_decay != nullptr) {
                ld = log_decay[th];
            } else {
                const float dec_in = bf16_to_f32_gdp(decay_logits[th]) + dt_bias_h;
                const float sp = dec_in <= 20.0f ? log1pf(expf(dec_in)) : dec_in;
                ld = -expf(a_log_h) * sp;
                if (has_lower_bound != 0u && ld < lower_bound) {
                    ld = lower_bound;
                }
            }
            s_decay = expf(ld);
            if (beta != nullptr) {
                s_beta[0] = beta[b_head_base];
                s_beta[1] = beta[b_head_base + 1u];
                s_beta[2] = beta[b_head_base + 2u];
            } else {
                s_beta[0] = sigmoid_gdp(bf16_to_f32_gdp(beta_logits[b_head_base]));
                s_beta[1] = sigmoid_gdp(bf16_to_f32_gdp(beta_logits[b_head_base + 1u]));
                s_beta[2] = sigmoid_gdp(bf16_to_f32_gdp(beta_logits[b_head_base + 2u]));
            }
        }
        __syncthreads();

        const float dec = s_decay;
        sA.x *= dec; sA.y *= dec; sA.z *= dec; sA.w *= dec;
        sB.x *= dec; sB.y *= dec; sB.z *= dec; sB.w *= dec;

        #pragma unroll
        for (std::uint32_t u = 0u; u < 3u; ++u) {
            const float4 kh = *reinterpret_cast<const float4*>(s_k[u] + d0);
            const float skA = wave32_sum_gdp(sA.x * kh.x + sA.y * kh.y + sA.z * kh.z + sA.w * kh.w);
            const float skB = wave32_sum_gdp(sB.x * kh.x + sB.y * kh.y + sB.z * kh.z + sB.w * kh.w);
            const float bu = s_beta[u];
            const float dA = bu * (s_v[u][wave * 2u] - skA);
            const float dB = bu * (s_v[u][wave * 2u + 1u] - skB);
            sA.x = fmaf(dA, kh.x, sA.x);
            sA.y = fmaf(dA, kh.y, sA.y);
            sA.z = fmaf(dA, kh.z, sA.z);
            sA.w = fmaf(dA, kh.w, sA.w);
            sB.x = fmaf(dB, kh.x, sB.x);
            sB.y = fmaf(dB, kh.y, sB.y);
            sB.z = fmaf(dB, kh.z, sB.z);
            sB.w = fmaf(dB, kh.w, sB.w);
        }

        const float4 qh = *reinterpret_cast<const float4*>(s_q + d0);
        const float outA = wave32_sum_gdp(sA.x * qh.x + sA.y * qh.y + sA.z * qh.z + sA.w * qh.w);
        const float outB = wave32_sum_gdp(sB.x * qh.x + sB.y * qh.y + sB.z * qh.z + sB.w * qh.w);
        if (lane == 0u) {
            output[th * v_head_dim + vi0] = f32_to_bf16_gdp(outA);
            output[th * v_head_dim + vi1] = f32_to_bf16_gdp(outB);
        }
        if (use_ring_snap && t < kGdpSnapshotSlots) {
            const std::uint32_t ring_out = (ring_in + 1u + t) % kGdpRingSize;
            float* snap_base = gdp_ring_slot_ptr(ssm_state, ssm_snapshots, slot, ssm_slot_stride, ring_out);
            *reinterpret_cast<float4*>(snap_base + row0_off + lane * 4u) = sA;
            *reinterpret_cast<float4*>(snap_base + row1_off + lane * 4u) = sB;
        }
        __syncthreads();
    }

    if (!use_ring_snap) {
        *reinterpret_cast<float4*>(s_row0 + lane * 4u) = sA;
        *reinterpret_cast<float4*>(s_row1 + lane * 4u) = sB;
    }
}

__global__ void __launch_bounds__(32) mistral5_gdp_recurrence_generic_batched_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ beta,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    bf16_t* __restrict__ output,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    std::size_t ssm_slot_stride,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    std::uint32_t record_snapshots) {
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t vi = blockIdx.x;
    const std::uint32_t lane_idx = blockIdx.z;
    const std::uint32_t slot = batch_desc->lane_slot[lane_idx];
    const std::uint32_t r_start = batch_desc->lane_row_start[lane_idx];
    const std::uint32_t r_count = batch_desc->lane_row_count[lane_idx];
    const std::uint32_t ring_in = batch_desc->lane_gdp_ring_idx[lane_idx] % kGdpRingSize;
    const bool use_ring_snap = (record_snapshots != 0u && ssm_snapshots != nullptr);
    const std::uint32_t lane = threadIdx.x;

    const std::size_t row_off = (static_cast<std::size_t>(h) * v_head_dim + vi) * qk_head_dim;
    float* cur_row = gdp_ring_slot_ptr(ssm_state, ssm_snapshots, slot, ssm_slot_stride, ring_in) + row_off;
    const float q_scale = rsqrtf(static_cast<float>(qk_head_dim));
    const float l2_eps = 1e-6f;

    for (std::uint32_t t = 0u; t < r_count; ++t) {
        const std::uint32_t row = r_start + t;
        float* s_row = cur_row;
        if (use_ring_snap && t < kGdpSnapshotSlots) {
            const std::uint32_t ring_out = (ring_in + 1u + t) % kGdpRingSize;
            s_row = gdp_ring_slot_ptr(ssm_state, ssm_snapshots, slot, ssm_slot_stride, ring_out) + row_off;
            for (std::uint32_t ki = lane; ki < qk_head_dim; ki += 32u) {
                s_row[ki] = cur_row[ki];
            }
        }
        const float decay = expf(log_decay[static_cast<std::size_t>(row) * num_heads + h]);
        for (std::uint32_t ki = lane; ki < qk_head_dim; ki += 32u) {
            s_row[ki] *= decay;
        }
        const std::size_t k_head_base =
            (static_cast<std::size_t>(row) * num_heads + h) * num_householder * qk_head_dim;
        const std::size_t v_head_base =
            (static_cast<std::size_t>(row) * num_heads + h) * num_householder * v_head_dim;
        const std::size_t b_head_base =
            (static_cast<std::size_t>(row) * num_heads + h) * num_householder;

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

        const bf16_t* q_row = q + (static_cast<std::size_t>(row) * num_heads + h) * qk_head_dim;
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
            output[(static_cast<std::size_t>(row) * num_heads + h) * v_head_dim + vi] =
                f32_to_bf16_gdp(out_v);
        }
        cur_row = s_row;
    }
}

__global__ void __launch_bounds__(256) mistral5_gdp_commit_ssm_batched_kernel(
    float* const* __restrict__ ssm_snapshots_layers,
    float* const* __restrict__ ssm_states_layers,
    const std::uint32_t* __restrict__ rollback_slots,
    const std::uint32_t* __restrict__ rollback_snap_indices,
    std::size_t ssm_elems,
    std::size_t ssm_slot_stride) {
    const std::uint32_t layer = blockIdx.y;
    const std::uint32_t rb = blockIdx.z;
    const std::uint32_t slot = rollback_slots[rb];
    const std::uint32_t snap_idx = rollback_snap_indices[rb];
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= ssm_elems) return;
    const float* src = ssm_snapshots_layers[layer] +
        (static_cast<std::size_t>(slot) * kGdpSnapshotSlots + snap_idx) * ssm_slot_stride;
    float* dst = ssm_states_layers[layer] + static_cast<std::size_t>(slot) * ssm_slot_stride;
    dst[idx] = src[idx];
}

__global__ void __launch_bounds__(256) mistral5_gdp_commit_conv_batched_kernel(
    bf16_t* const* __restrict__ q_snap_layers,
    bf16_t* const* __restrict__ q_state_layers,
    bf16_t* const* __restrict__ k_snap_layers,
    bf16_t* const* __restrict__ k_state_layers,
    bf16_t* const* __restrict__ v_snap_layers,
    bf16_t* const* __restrict__ v_state_layers,
    const std::uint32_t* __restrict__ rollback_slots,
    const std::uint32_t* __restrict__ rollback_snap_indices,
    std::size_t q_elems,
    std::size_t q_stride,
    std::size_t k_elems,
    std::size_t k_stride,
    std::size_t v_elems,
    std::size_t v_stride) {
    const std::uint32_t layer = blockIdx.y;
    const std::uint32_t rb = blockIdx.z;
    const std::uint32_t slot = rollback_slots[rb];
    const std::uint32_t snap_idx = rollback_snap_indices[rb];
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < q_elems) {
        const bf16_t* src = q_snap_layers[layer] +
            (static_cast<std::size_t>(slot) * kGdpSnapshotSlots + snap_idx) * q_stride;
        bf16_t* dst = q_state_layers[layer] + static_cast<std::size_t>(slot) * q_stride;
        dst[idx] = src[idx];
    }
    if (idx < k_elems) {
        const bf16_t* src = k_snap_layers[layer] +
            (static_cast<std::size_t>(slot) * kGdpSnapshotSlots + snap_idx) * k_stride;
        bf16_t* dst = k_state_layers[layer] + static_cast<std::size_t>(slot) * k_stride;
        dst[idx] = src[idx];
    }
    if (idx < v_elems) {
        const bf16_t* src = v_snap_layers[layer] +
            (static_cast<std::size_t>(slot) * kGdpSnapshotSlots + snap_idx) * v_stride;
        bf16_t* dst = v_state_layers[layer] + static_cast<std::size_t>(slot) * v_stride;
        dst[idx] = src[idx];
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

template <bool kBatched>
__global__ void __launch_bounds__(1024) mistral5_gdp_decode_mk_nh3_k128_v64_kernel(
    const bf16_t* __restrict__ q_in,
    const bf16_t* __restrict__ k_in,
    const bf16_t* __restrict__ v_in,
    const bf16_t* __restrict__ q_conv_w,
    const bf16_t* __restrict__ k_conv_w,
    const bf16_t* __restrict__ v_conv_w,
    bf16_t* __restrict__ q_conv_state,
    bf16_t* __restrict__ k_conv_state,
    bf16_t* __restrict__ v_conv_state,
    bf16_t* __restrict__ q_conv_snap,
    bf16_t* __restrict__ k_conv_snap,
    bf16_t* __restrict__ v_conv_snap,
    const bf16_t* __restrict__ decay_logits,
    const bf16_t* __restrict__ beta_logits,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const bf16_t* __restrict__ gate,
    const bf16_t* __restrict__ o_norm_w,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snap,
    bf16_t* __restrict__ output,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    std::size_t q_conv_slot_stride,
    std::size_t k_conv_slot_stride,
    std::size_t v_conv_slot_stride,
    std::size_t ssm_slot_stride,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t has_lower_bound,
    float lower_bound,
    float norm_eps,
    std::uint32_t record_snapshots) {
    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_v[3][64];
    __shared__ float s_rec[64];
    __shared__ float s_beta[3];
    __shared__ float s_decay;

    const std::uint32_t h = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t d0 = lane * 4u;

    std::uint32_t r_start = 0u;
    std::uint32_t r_count = rows;
    std::uint32_t slot = 0u;
    std::uint32_t ring_in = 0u;
    bf16_t* q_st_base = q_conv_state;
    bf16_t* k_st_base = k_conv_state;
    bf16_t* v_st_base = v_conv_state;
    float* s_st_base = ssm_state;
    float* s_sn_base = ssm_snap;
    std::size_t snap_q_stride = static_cast<std::size_t>(num_heads) * 128u * 3u;
    std::size_t snap_k_stride = static_cast<std::size_t>(num_heads) * 384u * 3u;
    std::size_t snap_v_stride = static_cast<std::size_t>(num_heads) * 192u * 3u;
    std::size_t snap_s_stride = static_cast<std::size_t>(num_heads) * 64u * 128u;
    const bool use_batched_ring = kBatched && (record_snapshots != 0u) && (ssm_snap != nullptr);
    if constexpr (kBatched) {
        const std::uint32_t lane_idx = blockIdx.y;
        slot = batch_desc->lane_slot[lane_idx];
        r_start = batch_desc->lane_row_start[lane_idx];
        r_count = batch_desc->lane_row_count[lane_idx];
        if (r_count == 0u) return;
        ring_in = batch_desc->lane_gdp_ring_idx[lane_idx] % kGdpRingSize;
        q_st_base = gdp_ring_slot_ptr(q_conv_state, q_conv_snap, slot, q_conv_slot_stride, ring_in);
        k_st_base = gdp_ring_slot_ptr(k_conv_state, k_conv_snap, slot, k_conv_slot_stride, ring_in);
        v_st_base = gdp_ring_slot_ptr(v_conv_state, v_conv_snap, slot, v_conv_slot_stride, ring_in);
        s_st_base = gdp_ring_slot_ptr(ssm_state, ssm_snap, slot, ssm_slot_stride, ring_in);
        snap_q_stride = q_conv_slot_stride;
        snap_k_stride = k_conv_slot_stride;
        snap_v_stride = v_conv_slot_stride;
        snap_s_stride = ssm_slot_stride;
    }

    const std::size_t head_s_base = static_cast<std::size_t>(h) * 64u * 128u;

    float4 s_reg[2];
    #pragma unroll
    for (std::uint32_t r = 0u; r < 2u; ++r) {
        const std::uint32_t vi = wave * 2u + r;
        s_reg[r] = *reinterpret_cast<const float4*>(
            s_st_base + head_s_base + static_cast<std::size_t>(vi) * 128u + d0);
    }

    const bf16_t* conv_in_ptr = nullptr;
    const bf16_t* conv_w_ptr = nullptr;
    bf16_t* conv_st_base = nullptr;
    bf16_t* conv_all_states = nullptr;
    bf16_t* conv_all_snaps = nullptr;
    std::size_t conv_sn_stride = 0u;
    std::uint32_t conv_total_ch = 0u;
    std::uint32_t conv_ch = 0u;
    float* conv_s_dst = nullptr;
    float conv_h0 = 0.0f;
    float conv_h1 = 0.0f;
    float conv_h2 = 0.0f;
    float conv_w0 = 0.0f;
    float conv_w1 = 0.0f;
    float conv_w2 = 0.0f;
    float conv_w3 = 0.0f;
    if (tid < 704u) {
        if (tid < 128u) {
            conv_in_ptr = q_in;
            conv_w_ptr = q_conv_w;
            conv_st_base = q_st_base;
            conv_all_states = q_conv_state;
            conv_all_snaps = q_conv_snap;
            conv_sn_stride = snap_q_stride;
            conv_total_ch = num_heads * 128u;
            conv_ch = h * 128u + tid;
            conv_s_dst = &s_q[tid];
        } else if (tid < 512u) {
            const std::uint32_t idx = tid - 128u;
            conv_in_ptr = k_in;
            conv_w_ptr = k_conv_w;
            conv_st_base = k_st_base;
            conv_all_states = k_conv_state;
            conv_all_snaps = k_conv_snap;
            conv_sn_stride = snap_k_stride;
            conv_total_ch = num_heads * 384u;
            conv_ch = h * 384u + idx;
            conv_s_dst = &s_k[idx >> 7u][idx & 127u];
        } else {
            const std::uint32_t idx = tid - 512u;
            conv_in_ptr = v_in;
            conv_w_ptr = v_conv_w;
            conv_st_base = v_st_base;
            conv_all_states = v_conv_state;
            conv_all_snaps = v_conv_snap;
            conv_sn_stride = snap_v_stride;
            conv_total_ch = num_heads * 192u;
            conv_ch = h * 192u + idx;
            conv_s_dst = &s_v[idx >> 6u][idx & 63u];
        }
        const bf16_t* w = conv_w_ptr + static_cast<std::size_t>(conv_ch) * 4u;
        conv_w0 = bf16_to_f32_gdp(w[0]);
        conv_w1 = bf16_to_f32_gdp(w[1]);
        conv_w2 = bf16_to_f32_gdp(w[2]);
        conv_w3 = bf16_to_f32_gdp(w[3]);
        const bf16_t* st = conv_st_base + static_cast<std::size_t>(conv_ch) * 3u;
        conv_h0 = bf16_to_f32_gdp(st[0]);
        conv_h1 = bf16_to_f32_gdp(st[1]);
        conv_h2 = bf16_to_f32_gdp(st[2]);
    }

    constexpr float kQScale = 0.08838834764831845f;
    constexpr float kL2Eps = 1e-6f;

    for (std::uint32_t lt = 0u; lt < r_count; ++lt) {
        const std::uint32_t t = r_start + lt;
        if (tid < 704u) {
            const float x = bf16_to_f32_gdp(conv_in_ptr[static_cast<std::size_t>(t) * conv_total_ch + conv_ch]);
            const float y = conv_w0 * conv_h0 + conv_w1 * conv_h1 + conv_w2 * conv_h2 + conv_w3 * x;
            const bf16_t nh0 = f32_to_bf16_gdp(conv_h1);
            const bf16_t nh1 = f32_to_bf16_gdp(conv_h2);
            const bf16_t nh2 = f32_to_bf16_gdp(x);
            conv_h0 = bf16_to_f32_gdp(nh0);
            conv_h1 = bf16_to_f32_gdp(nh1);
            conv_h2 = bf16_to_f32_gdp(nh2);
            if constexpr (kBatched) {
                if (use_batched_ring && conv_all_snaps != nullptr && lt < kGdpSnapshotSlots) {
                    const std::uint32_t ring_out = (ring_in + 1u + lt) % kGdpRingSize;
                    bf16_t* dst = gdp_ring_slot_ptr(conv_all_states, conv_all_snaps, slot, conv_sn_stride, ring_out) +
                                  static_cast<std::size_t>(conv_ch) * 3u;
                    dst[0] = nh0;
                    dst[1] = nh1;
                    dst[2] = nh2;
                }
            } else {
                if (conv_all_snaps != nullptr && lt < kGdpSnapshotSlots && (lt + 1u < r_count)) {
                    bf16_t* dst = conv_all_snaps +
                                  static_cast<std::size_t>(lt) * conv_sn_stride +
                                  static_cast<std::size_t>(conv_ch) * 3u;
                    dst[0] = nh0;
                    dst[1] = nh1;
                    dst[2] = nh2;
                }
            }
            *conv_s_dst = bf16_to_f32_gdp(f32_to_bf16_gdp(silu_gdp(y)));
        }
        if (tid == 704u) {
            const std::size_t th = static_cast<std::size_t>(t) * num_heads + h;
            const float dec_in = bf16_to_f32_gdp(decay_logits[th]) + dt_bias[h];
            const float sp = dec_in <= 20.0f ? log1pf(expf(dec_in)) : dec_in;
            float ld = -expf(a_log[h]) * sp;
            if (has_lower_bound != 0u && ld < lower_bound) {
                ld = lower_bound;
            }
            s_decay = expf(ld);
            const std::size_t b_base = th * 3u;
            s_beta[0] = sigmoid_gdp(bf16_to_f32_gdp(beta_logits[b_base + 0u]));
            s_beta[1] = sigmoid_gdp(bf16_to_f32_gdp(beta_logits[b_base + 1u]));
            s_beta[2] = sigmoid_gdp(bf16_to_f32_gdp(beta_logits[b_base + 2u]));
        }
        __syncthreads();

        if (wave < 4u) {
            float* vec = (wave < 3u) ? s_k[wave] : s_q;
            const float x0 = vec[d0 + 0u];
            const float x1 = vec[d0 + 1u];
            const float x2 = vec[d0 + 2u];
            const float x3 = vec[d0 + 3u];
            const float inv_n = rsqrtf(wave32_sum_gdp(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) + kL2Eps) *
                                (wave < 3u ? 1.0f : kQScale);
            vec[d0 + 0u] = x0 * inv_n;
            vec[d0 + 1u] = x1 * inv_n;
            vec[d0 + 2u] = x2 * inv_n;
            vec[d0 + 3u] = x3 * inv_n;
        }
        __syncthreads();

        const float dec = s_decay;
        #pragma unroll
        for (std::uint32_t r = 0u; r < 2u; ++r) {
            s_reg[r].x *= dec;
            s_reg[r].y *= dec;
            s_reg[r].z *= dec;
            s_reg[r].w *= dec;
        }

        #pragma unroll 1
        for (std::uint32_t u = 0u; u < 3u; ++u) {
            const float4 kh = *reinterpret_cast<const float4*>(s_k[u] + d0);
            const float bu = s_beta[u];
            #pragma unroll
            for (std::uint32_t r = 0u; r < 2u; ++r) {
                const float sk = wave32_sum_gdp(
                    s_reg[r].x * kh.x + s_reg[r].y * kh.y + s_reg[r].z * kh.z + s_reg[r].w * kh.w);
                const float delta = bu * (s_v[u][wave * 2u + r] - sk);
                s_reg[r].x = fmaf(delta, kh.x, s_reg[r].x);
                s_reg[r].y = fmaf(delta, kh.y, s_reg[r].y);
                s_reg[r].z = fmaf(delta, kh.z, s_reg[r].z);
                s_reg[r].w = fmaf(delta, kh.w, s_reg[r].w);
            }
        }

        const float4 qh = *reinterpret_cast<const float4*>(s_q + d0);
        #pragma unroll
        for (std::uint32_t r = 0u; r < 2u; ++r) {
            const float out_v = wave32_sum_gdp(
                s_reg[r].x * qh.x + s_reg[r].y * qh.y + s_reg[r].z * qh.z + s_reg[r].w * qh.w);
            if (lane == 0u) {
                s_rec[wave * 2u + r] = bf16_to_f32_gdp(f32_to_bf16_gdp(out_v));
            }
        }
        if constexpr (kBatched) {
            if (use_batched_ring && lt < kGdpSnapshotSlots) {
                const std::uint32_t ring_out = (ring_in + 1u + lt) % kGdpRingSize;
                float* sn_base = gdp_ring_slot_ptr(ssm_state, ssm_snap, slot, snap_s_stride, ring_out) + head_s_base;
                #pragma unroll
                for (std::uint32_t r = 0u; r < 2u; ++r) {
                    const std::uint32_t vi = wave * 2u + r;
                    *reinterpret_cast<float4*>(sn_base + static_cast<std::size_t>(vi) * 128u + d0) = s_reg[r];
                }
            }
        } else {
            if (s_sn_base != nullptr && lt < kGdpSnapshotSlots && (lt + 1u < r_count)) {
                float* sn_base = s_sn_base + static_cast<std::size_t>(lt) * snap_s_stride + head_s_base;
                #pragma unroll
                for (std::uint32_t r = 0u; r < 2u; ++r) {
                    const std::uint32_t vi = wave * 2u + r;
                    *reinterpret_cast<float4*>(sn_base + static_cast<std::size_t>(vi) * 128u + d0) = s_reg[r];
                }
            }
        }
        __syncthreads();

        if (wave == 0u) {
            const std::size_t g_base = (static_cast<std::size_t>(t) * num_heads + h) * 64u;
            const std::size_t w_base = static_cast<std::size_t>(h) * 64u;
            const float g0 = s_rec[lane] * silu_gdp(bf16_to_f32_gdp(gate[g_base + lane]));
            const float g1 = s_rec[lane + 32u] * silu_gdp(bf16_to_f32_gdp(gate[g_base + lane + 32u]));
            const float inv_rms = rsqrtf(wave32_sum_gdp(g0 * g0 + g1 * g1) * (1.0f / 64.0f) + norm_eps);
            output[g_base + lane] =
                f32_to_bf16_gdp(g0 * inv_rms * bf16_to_f32_gdp(o_norm_w[w_base + lane]));
            output[g_base + lane + 32u] =
                f32_to_bf16_gdp(g1 * inv_rms * bf16_to_f32_gdp(o_norm_w[w_base + lane + 32u]));
        }
        if (lt + 1u < r_count) __syncthreads();
    }

    if (!use_batched_ring) {
        if (tid < 704u) {
            bf16_t* st = conv_st_base + static_cast<std::size_t>(conv_ch) * 3u;
            st[0] = f32_to_bf16_gdp(conv_h0);
            st[1] = f32_to_bf16_gdp(conv_h1);
            st[2] = f32_to_bf16_gdp(conv_h2);
        }
        #pragma unroll
        for (std::uint32_t r = 0u; r < 2u; ++r) {
            const std::uint32_t vi = wave * 2u + r;
            *reinterpret_cast<float4*>(
                s_st_base + head_s_base + static_cast<std::size_t>(vi) * 128u + d0) = s_reg[r];
        }
    }
}

SHELF_M5_KERNEL_NS_END

hipError_t launch_gdp_conv1d_silu(
    const bf16_t* input,
    const bf16_t* weight,
    bf16_t* conv_state,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t channels,
    std::uint32_t kernel_size,
    hipStream_t stream,
    bf16_t* conv_snapshots) {
    if (rows == 0u || channels == 0u) return hipSuccess;
    const dim3 grid((channels + 255u) / 256u);
    if (kernel_size == 4u) {
        if (conv_snapshots == nullptr && rows >= 16u) {
            const dim3 pgrid((channels + 255u) / 256u, (rows + 31u) / 32u, 1u);
            SHELF_M5_LAUNCH(
                mistral5_gdp_conv1d_silu_k4_prefill_kernel, pgrid, dim3(256u), 0u, stream,
                input, weight, conv_state, output, rows, channels);
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;
            SHELF_M5_LAUNCH(
                mistral5_gdp_conv1d_k4_update_state_kernel, grid, dim3(256u), 0u, stream,
                input, conv_state, rows, channels);
            return hipGetLastError();
        }
        SHELF_M5_LAUNCH(
            mistral5_gdp_conv1d_silu_k4_kernel, grid, dim3(256u), 0u, stream,
            input, weight, conv_state, conv_snapshots, output, rows, channels);
    } else {
        SHELF_M5_LAUNCH(
            mistral5_gdp_conv1d_silu_generic_kernel, grid, dim3(256u), 0u, stream,
            input, weight, conv_state, conv_snapshots, output, rows, channels, kernel_size);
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
    SHELF_M5_LAUNCH(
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
    hipStream_t stream,
    float* wy_workspace,
    std::size_t wy_workspace_floats,
    float* ssm_snapshots) {
    if (rows == 0u || num_heads == 0u || v_head_dim == 0u) return hipSuccess;

    // S3-B Prefill (T >= 32): Chunked WY/UT kernel in strict FP32 when workspace fits.
    if (ssm_snapshots == nullptr && rows >= 32u && num_householder == 3u && qk_head_dim <= 128u && wy_workspace != nullptr) {
        const std::uint32_t num_chunks = (rows + kWyC - 1u) / kWyC;
        const std::size_t need =
            static_cast<std::size_t>(num_chunks) * num_heads * wy_chunk_head_stride_floats(qk_head_dim, v_head_dim);
        if (need <= wy_workspace_floats) {
            if (qk_head_dim == 128u && v_head_dim == 64u) {
                const dim3 prep_grid(num_chunks, num_heads, 1u);
                SHELF_M5_LAUNCH(
                    mistral5_gdp_prefill_wy_prep_wmma_kernel, prep_grid, dim3(128u), 0u, stream,
                    q, k, v, log_decay, beta, wy_workspace, rows, num_heads);
                const hipError_t err = hipGetLastError();
                if (err != hipSuccess) return err;

                const dim3 scan_grid(4u, num_heads, 1u);
                SHELF_M5_LAUNCH(
                    mistral5_gdp_prefill_wy_scan_wmma_kernel, scan_grid, dim3(128u), 0u, stream,
                    wy_workspace, ssm_state, output, rows, num_chunks, num_heads);
                return hipGetLastError();
            }
            const dim3 prep_grid(num_chunks, num_heads, 1u);
            SHELF_M5_LAUNCH(
                mistral5_gdp_prefill_wy_prep_kernel, prep_grid, dim3(128u), 0u, stream,
                q, k, v, log_decay, beta, wy_workspace, rows, num_heads, qk_head_dim, v_head_dim);
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;

            const dim3 scan_grid((v_head_dim + 7u) / 8u, num_heads, 1u);
            SHELF_M5_LAUNCH(
                mistral5_gdp_prefill_wy_scan_kernel, scan_grid, dim3(128u), 0u, stream,
                wy_workspace, ssm_state, output, rows, num_chunks, num_heads, qk_head_dim, v_head_dim);
            return hipGetLastError();
        }
    }

    // S3-B Decode (M=1..16): Wave32 register-resident float4 kernel for qk_head_dim=128, n_h=3.
    if (rows <= 16u && num_householder == 3u && qk_head_dim == 128u && (v_head_dim % 8u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(ssm_state) % 16u) == 0u &&
        (ssm_snapshots == nullptr || (reinterpret_cast<std::uintptr_t>(ssm_snapshots) % 16u) == 0u)) {
        const dim3 grid(v_head_dim / 8u, num_heads, 1u);
        SHELF_M5_LAUNCH(
            mistral5_gdp_decode_wave32_nh3_k128_kernel, grid, dim3(128u), 0u, stream,
            q, k, v, log_decay, beta, nullptr, nullptr, nullptr, nullptr, 0u, 0.0f,
            ssm_state, ssm_snapshots, output, rows, num_heads, v_head_dim);
        return hipGetLastError();
    }

    const dim3 grid(v_head_dim, num_heads, 1u);
    if (qk_head_dim <= 128u) {
        SHELF_M5_LAUNCH(
            mistral5_gdp_recurrence_k128_kernel, grid, dim3(32u), 0u, stream,
            q, k, v, log_decay, beta, ssm_state, ssm_snapshots, output,
            rows, num_heads, qk_head_dim, v_head_dim, num_householder);
    } else {
        SHELF_M5_LAUNCH(
            mistral5_gdp_recurrence_generic_kernel, grid, dim3(32u), 0u, stream,
            q, k, v, log_decay, beta, ssm_state, ssm_snapshots, output,
            rows, num_heads, qk_head_dim, v_head_dim, num_householder);
    }
    return hipGetLastError();
}

hipError_t launch_gdp_decode_fused_gates(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* decay_logits,
    const bf16_t* beta_logits,
    const float* a_log,
    const float* dt_bias,
    float* ssm_state,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream,
    float* ssm_snapshots) {
    if (rows == 0u || num_heads == 0u || v_head_dim == 0u) return hipSuccess;
    if (num_householder != 3u || qk_head_dim != 128u || (v_head_dim % 8u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(ssm_state) % 16u) != 0u ||
        (ssm_snapshots != nullptr && (reinterpret_cast<std::uintptr_t>(ssm_snapshots) % 16u) != 0u)) {
        return hipErrorNotSupported;
    }
    const dim3 grid(v_head_dim / 8u, num_heads, 1u);
    SHELF_M5_LAUNCH(
        mistral5_gdp_decode_wave32_nh3_k128_kernel, grid, dim3(128u), 0u, stream,
        q, k, v, nullptr, nullptr, decay_logits, beta_logits, a_log, dt_bias,
        has_lower_bound ? 1u : 0u, lower_bound, ssm_state, ssm_snapshots, output,
        rows, num_heads, v_head_dim);
    return hipGetLastError();
}

hipError_t launch_gdp_commit_snapshot_f32(
    const float* ssm_snapshots,
    float* ssm_state,
    std::size_t elems_per_slot,
    std::uint32_t slot_index,
    hipStream_t stream) {
    if (elems_per_slot == 0u) return hipSuccess;
    if (ssm_snapshots == nullptr || ssm_state == nullptr || slot_index >= kGdpSnapshotSlots) {
        return hipErrorInvalidValue;
    }
    const float* src = ssm_snapshots + static_cast<std::size_t>(slot_index) * elems_per_slot;
    const std::uint32_t blocks = static_cast<std::uint32_t>((elems_per_slot + 255u) / 256u);
    SHELF_M5_LAUNCH(
        mistral5_gdp_commit_snapshot_f32_kernel, dim3(blocks), dim3(256u), 0u, stream,
        src, ssm_state, elems_per_slot);
    return hipGetLastError();
}

hipError_t launch_gdp_commit_snapshot_bf16(
    const bf16_t* conv_snapshots,
    bf16_t* conv_state,
    std::size_t elems_per_slot,
    std::uint32_t slot_index,
    hipStream_t stream) {
    if (elems_per_slot == 0u) return hipSuccess;
    if (conv_snapshots == nullptr || conv_state == nullptr || slot_index >= kGdpSnapshotSlots) {
        return hipErrorInvalidValue;
    }
    const bf16_t* src = conv_snapshots + static_cast<std::size_t>(slot_index) * elems_per_slot;
    const std::uint32_t blocks = static_cast<std::uint32_t>((elems_per_slot + 255u) / 256u);
    SHELF_M5_LAUNCH(
        mistral5_gdp_commit_snapshot_bf16_kernel, dim3(blocks), dim3(256u), 0u, stream,
        src, conv_state, elems_per_slot);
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
    SHELF_M5_LAUNCH(
        mistral5_gdp_mamba2_gated_rmsnorm_kernel, grid, dim3(32u), 0u, stream,
        rec_out, gate, weight, output, num_heads, v_head_dim, eps);
    return hipGetLastError();
}

hipError_t launch_gdp_conv1d_silu_batched(
    const bf16_t* input,
    const bf16_t* weight,
    bf16_t* conv_state,
    std::size_t conv_slot_stride,
    bf16_t* output,
    const Mistral5BatchDescriptor* batch_desc,
    std::uint32_t num_lanes,
    std::uint32_t channels,
    std::uint32_t kernel_size,
    hipStream_t stream,
    bf16_t* conv_snapshots,
    bool record_snapshots) {
    if (num_lanes == 0u || channels == 0u) return hipSuccess;
    if (batch_desc == nullptr) return hipErrorInvalidValue;
    const dim3 grid((channels + 255u) / 256u, num_lanes, 1u);
    const std::uint32_t rec = record_snapshots ? 1u : 0u;
    if (kernel_size == 4u) {
        SHELF_M5_LAUNCH(
            mistral5_gdp_conv1d_silu_k4_batched_kernel, grid, dim3(256u), 0u, stream,
            input, weight, conv_state, conv_snapshots, output, batch_desc, conv_slot_stride, channels, rec);
    } else {
        SHELF_M5_LAUNCH(
            mistral5_gdp_conv1d_silu_generic_batched_kernel, grid, dim3(256u), 0u, stream,
            input, weight, conv_state, conv_snapshots, output, batch_desc, conv_slot_stride, channels, kernel_size, rec);
    }
    return hipGetLastError();
}

hipError_t launch_gdp_decode_fused_gates_batched(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* decay_logits,
    const bf16_t* beta_logits,
    const float* a_log,
    const float* dt_bias,
    float* ssm_state,
    std::size_t ssm_slot_stride,
    bf16_t* output,
    const Mistral5BatchDescriptor* batch_desc,
    std::uint32_t num_lanes,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream,
    float* ssm_snapshots,
    bool record_snapshots) {
    if (num_lanes == 0u || num_heads == 0u || v_head_dim == 0u) return hipSuccess;
    if (batch_desc == nullptr || num_householder != 3u || qk_head_dim != 128u || (v_head_dim % 8u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(ssm_state) % 16u) != 0u || ((ssm_slot_stride * sizeof(float)) % 16u) != 0u ||
        (ssm_snapshots != nullptr && (reinterpret_cast<std::uintptr_t>(ssm_snapshots) % 16u) != 0u)) {
        return hipErrorNotSupported;
    }
    const dim3 grid(v_head_dim / 8u, num_heads, num_lanes);
    SHELF_M5_LAUNCH(
        mistral5_gdp_decode_wave32_nh3_k128_batched_kernel, grid, dim3(128u), 0u, stream,
        q, k, v, nullptr, nullptr, decay_logits, beta_logits, a_log, dt_bias,
        has_lower_bound ? 1u : 0u, lower_bound, ssm_state, ssm_snapshots, output,
        batch_desc, ssm_slot_stride, num_heads, v_head_dim, record_snapshots ? 1u : 0u);
    return hipGetLastError();
}

hipError_t launch_gdp_recurrence_batched(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const float* log_decay,
    const float* beta,
    float* ssm_state,
    std::size_t ssm_slot_stride,
    bf16_t* output,
    const Mistral5BatchDescriptor* batch_desc,
    std::uint32_t num_lanes,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    hipStream_t stream,
    float* ssm_snapshots,
    bool record_snapshots) {
    if (num_lanes == 0u || num_heads == 0u || v_head_dim == 0u) return hipSuccess;
    if (batch_desc == nullptr) return hipErrorInvalidValue;
    const std::uint32_t rec = record_snapshots ? 1u : 0u;
    if (num_householder == 3u && qk_head_dim == 128u && (v_head_dim % 8u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(ssm_state) % 16u) == 0u && ((ssm_slot_stride * sizeof(float)) % 16u) == 0u &&
        (ssm_snapshots == nullptr || (reinterpret_cast<std::uintptr_t>(ssm_snapshots) % 16u) == 0u)) {
        const dim3 grid(v_head_dim / 8u, num_heads, num_lanes);
        SHELF_M5_LAUNCH(
            mistral5_gdp_decode_wave32_nh3_k128_batched_kernel, grid, dim3(128u), 0u, stream,
            q, k, v, log_decay, beta, nullptr, nullptr, nullptr, nullptr, 0u, 0.0f,
            ssm_state, ssm_snapshots, output, batch_desc, ssm_slot_stride, num_heads, v_head_dim, rec);
        return hipGetLastError();
    }
    const dim3 grid(v_head_dim, num_heads, num_lanes);
    SHELF_M5_LAUNCH(
        mistral5_gdp_recurrence_generic_batched_kernel, grid, dim3(32u), 0u, stream,
        q, k, v, log_decay, beta, ssm_state, ssm_snapshots, output,
        batch_desc, ssm_slot_stride, num_heads, qk_head_dim, v_head_dim, num_householder, rec);
    return hipGetLastError();
}

hipError_t launch_gdp_commit_snapshots_batched(
    float* const* ssm_snapshots_layers,
    float* const* ssm_states_layers,
    bf16_t* const* q_conv_snapshots_layers,
    bf16_t* const* q_conv_states_layers,
    bf16_t* const* k_conv_snapshots_layers,
    bf16_t* const* k_conv_states_layers,
    bf16_t* const* v_conv_snapshots_layers,
    bf16_t* const* v_conv_states_layers,
    const std::uint32_t* rollback_slots,
    const std::uint32_t* rollback_snap_indices,
    std::uint32_t num_rollback_lanes,
    std::uint32_t num_gdp_layers,
    std::size_t ssm_elems,
    std::size_t ssm_slot_stride,
    std::size_t q_conv_elems,
    std::size_t q_conv_slot_stride,
    std::size_t k_conv_elems,
    std::size_t k_conv_slot_stride,
    std::size_t v_conv_elems,
    std::size_t v_conv_slot_stride,
    hipStream_t stream) {
    if (num_rollback_lanes == 0u || num_gdp_layers == 0u) return hipSuccess;
    if (ssm_elems > 0u) {
        const dim3 grid(static_cast<std::uint32_t>((ssm_elems + 255u) / 256u), num_gdp_layers, num_rollback_lanes);
        SHELF_M5_LAUNCH(
            mistral5_gdp_commit_ssm_batched_kernel, grid, dim3(256u), 0u, stream,
            ssm_snapshots_layers, ssm_states_layers, rollback_slots, rollback_snap_indices,
            ssm_elems, ssm_slot_stride);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
    }
    const std::size_t max_conv = (q_conv_elems > k_conv_elems)
        ? (q_conv_elems > v_conv_elems ? q_conv_elems : v_conv_elems)
        : (k_conv_elems > v_conv_elems ? k_conv_elems : v_conv_elems);
    if (max_conv > 0u) {
        const dim3 grid(static_cast<std::uint32_t>((max_conv + 255u) / 256u), num_gdp_layers, num_rollback_lanes);
        SHELF_M5_LAUNCH(
            mistral5_gdp_commit_conv_batched_kernel, grid, dim3(256u), 0u, stream,
            q_conv_snapshots_layers, q_conv_states_layers,
            k_conv_snapshots_layers, k_conv_states_layers,
            v_conv_snapshots_layers, v_conv_states_layers,
            rollback_slots, rollback_snap_indices,
            q_conv_elems, q_conv_slot_stride,
            k_conv_elems, k_conv_slot_stride,
            v_conv_elems, v_conv_slot_stride);
        return hipGetLastError();
    }
    return hipSuccess;
}

hipError_t launch_gdp_decode_mk(
    const bf16_t* q_in,
    const bf16_t* k_in,
    const bf16_t* v_in,
    const bf16_t* q_conv_weight,
    const bf16_t* k_conv_weight,
    const bf16_t* v_conv_weight,
    bf16_t* q_conv_state,
    bf16_t* k_conv_state,
    bf16_t* v_conv_state,
    const bf16_t* decay_logits,
    const bf16_t* beta_logits,
    const float* a_log,
    const float* dt_bias,
    const bf16_t* gate,
    const bf16_t* o_norm_weight,
    float* ssm_state,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    std::uint32_t conv_kernel_size,
    bool has_lower_bound,
    float lower_bound,
    float norm_eps,
    hipStream_t stream,
    bf16_t* q_conv_snapshots,
    bf16_t* k_conv_snapshots,
    bf16_t* v_conv_snapshots,
    float* ssm_snapshots) {
    if (rows == 0u || num_heads == 0u) return hipSuccess;
    if (rows > 4u || num_householder != 3u || qk_head_dim != 128u ||
        v_head_dim != 64u || conv_kernel_size != 4u ||
        (reinterpret_cast<std::uintptr_t>(ssm_state) % 16u) != 0u ||
        (ssm_snapshots != nullptr && (reinterpret_cast<std::uintptr_t>(ssm_snapshots) % 16u) != 0u)) {
        return hipErrorNotSupported;
    }
    SHELF_M5_LAUNCH(
        (mistral5_gdp_decode_mk_nh3_k128_v64_kernel<false>),
        dim3(num_heads), dim3(1024u), 0u, stream,
        q_in, k_in, v_in,
        q_conv_weight, k_conv_weight, v_conv_weight,
        q_conv_state, k_conv_state, v_conv_state,
        q_conv_snapshots, k_conv_snapshots, v_conv_snapshots,
        decay_logits, beta_logits, a_log, dt_bias,
        gate, o_norm_weight, ssm_state, ssm_snapshots, output,
        nullptr, 0u, 0u, 0u, 0u,
        rows, num_heads, has_lower_bound ? 1u : 0u, lower_bound, norm_eps,
        ssm_snapshots != nullptr ? 1u : 0u);
    return hipGetLastError();
}

hipError_t launch_gdp_decode_mk_batched(
    const bf16_t* q_in,
    const bf16_t* k_in,
    const bf16_t* v_in,
    const bf16_t* q_conv_weight,
    const bf16_t* k_conv_weight,
    const bf16_t* v_conv_weight,
    bf16_t* q_conv_state,
    std::size_t q_conv_slot_stride,
    bf16_t* k_conv_state,
    std::size_t k_conv_slot_stride,
    bf16_t* v_conv_state,
    std::size_t v_conv_slot_stride,
    const bf16_t* decay_logits,
    const bf16_t* beta_logits,
    const float* a_log,
    const float* dt_bias,
    const bf16_t* gate,
    const bf16_t* o_norm_weight,
    float* ssm_state,
    std::size_t ssm_slot_stride,
    bf16_t* output,
    const Mistral5BatchDescriptor* batch_desc,
    std::uint32_t num_lanes,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    std::uint32_t conv_kernel_size,
    bool has_lower_bound,
    float lower_bound,
    float norm_eps,
    hipStream_t stream,
    bf16_t* q_conv_snapshots,
    bf16_t* k_conv_snapshots,
    bf16_t* v_conv_snapshots,
    float* ssm_snapshots,
    bool record_snapshots) {
    if (num_lanes == 0u || num_heads == 0u) return hipSuccess;
    if (batch_desc == nullptr || num_householder != 3u || qk_head_dim != 128u ||
        v_head_dim != 64u || conv_kernel_size != 4u ||
        (reinterpret_cast<std::uintptr_t>(ssm_state) % 16u) != 0u ||
        ((ssm_slot_stride * sizeof(float)) % 16u) != 0u ||
        (ssm_snapshots != nullptr && (reinterpret_cast<std::uintptr_t>(ssm_snapshots) % 16u) != 0u)) {
        return hipErrorNotSupported;
    }
    SHELF_M5_LAUNCH(
        (mistral5_gdp_decode_mk_nh3_k128_v64_kernel<true>),
        dim3(num_heads, num_lanes), dim3(1024u), 0u, stream,
        q_in, k_in, v_in,
        q_conv_weight, k_conv_weight, v_conv_weight,
        q_conv_state, k_conv_state, v_conv_state,
        q_conv_snapshots, k_conv_snapshots, v_conv_snapshots,
        decay_logits, beta_logits, a_log, dt_bias,
        gate, o_norm_weight, ssm_state, ssm_snapshots, output,
        batch_desc, q_conv_slot_stride, k_conv_slot_stride, v_conv_slot_stride, ssm_slot_stride,
        0u, num_heads, has_lower_bound ? 1u : 0u, lower_bound, norm_eps,
        record_snapshots ? 1u : 0u);
    return hipGetLastError();
}

}
