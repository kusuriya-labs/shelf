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

__global__ void __launch_bounds__(256) mistral5_gdp_conv1d_silu_k4_batched_kernel(
    const bf16_t* __restrict__ input,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ conv_state,
    bf16_t* __restrict__ conv_snapshots,
    bf16_t* __restrict__ output,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    std::size_t conv_slot_stride,
    std::uint32_t channels) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const std::uint32_t lane_idx = blockIdx.y;
    const std::uint32_t slot = batch_desc->lane_slot[lane_idx];
    const std::uint32_t r_start = batch_desc->lane_row_start[lane_idx];
    const std::uint32_t r_count = batch_desc->lane_row_count[lane_idx];

    const bf16_t* w = weight + static_cast<std::size_t>(c) * 4u;
    const float w0 = bf16_to_f32_gdp(w[0]);
    const float w1 = bf16_to_f32_gdp(w[1]);
    const float w2 = bf16_to_f32_gdp(w[2]);
    const float w3 = bf16_to_f32_gdp(w[3]);

    bf16_t* st = conv_state + static_cast<std::size_t>(slot) * conv_slot_stride + static_cast<std::size_t>(c) * 3u;
    float h0 = bf16_to_f32_gdp(st[0]);
    float h1 = bf16_to_f32_gdp(st[1]);
    float h2 = bf16_to_f32_gdp(st[2]);
    bf16_t* snap_slot_base = conv_snapshots != nullptr
        ? (conv_snapshots + static_cast<std::size_t>(slot) * kGdpSnapshotSlots * conv_slot_stride)
        : nullptr;

    for (std::uint32_t t = 0u; t < r_count; ++t) {
        const std::uint32_t row = r_start + t;
        const float x = bf16_to_f32_gdp(input[static_cast<std::size_t>(row) * channels + c]);
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        output[static_cast<std::size_t>(row) * channels + c] = f32_to_bf16_gdp(silu_gdp(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (snap_slot_base != nullptr && t < kGdpSnapshotSlots) {
            bf16_t* dst = snap_slot_base + static_cast<std::size_t>(t) * conv_slot_stride +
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

__global__ void __launch_bounds__(256) mistral5_gdp_conv1d_silu_generic_batched_kernel(
    const bf16_t* __restrict__ input,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ conv_state,
    bf16_t* __restrict__ conv_snapshots,
    bf16_t* __restrict__ output,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    std::size_t conv_slot_stride,
    std::uint32_t channels,
    std::uint32_t kernel_size) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const std::uint32_t lane_idx = blockIdx.y;
    const std::uint32_t slot = batch_desc->lane_slot[lane_idx];
    const std::uint32_t r_start = batch_desc->lane_row_start[lane_idx];
    const std::uint32_t r_count = batch_desc->lane_row_count[lane_idx];

    const std::uint32_t hist = kernel_size > 1u ? (kernel_size - 1u) : 0u;
    const std::uint32_t hist_stride = hist > 0u ? hist : 1u;
    const bf16_t* w = weight + static_cast<std::size_t>(c) * kernel_size;
    bf16_t* st = conv_state + static_cast<std::size_t>(slot) * conv_slot_stride + static_cast<std::size_t>(c) * hist_stride;
    bf16_t* snap_slot_base = conv_snapshots != nullptr
        ? (conv_snapshots + static_cast<std::size_t>(slot) * kGdpSnapshotSlots * conv_slot_stride)
        : nullptr;

    for (std::uint32_t t = 0u; t < r_count; ++t) {
        const std::uint32_t row = r_start + t;
        const float x = bf16_to_f32_gdp(input[static_cast<std::size_t>(row) * channels + c]);
        float y = bf16_to_f32_gdp(w[kernel_size - 1u]) * x;
        for (std::uint32_t j = 0u; j < hist; ++j) {
            y += bf16_to_f32_gdp(w[j]) * bf16_to_f32_gdp(st[j]);
        }
        output[static_cast<std::size_t>(row) * channels + c] = f32_to_bf16_gdp(silu_gdp(y));
        if (hist > 0u) {
            for (std::uint32_t j = 0u; j + 1u < hist; ++j) {
                st[j] = st[j + 1u];
            }
            st[hist - 1u] = f32_to_bf16_gdp(x);
        }
        if (snap_slot_base != nullptr && t < kGdpSnapshotSlots) {
            bf16_t* dst = snap_slot_base + static_cast<std::size_t>(t) * conv_slot_stride +
                          static_cast<std::size_t>(c) * hist_stride;
            for (std::uint32_t j = 0u; j < hist_stride; ++j) {
                dst[j] = st[j];
            }
        }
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
    std::uint32_t v_head_dim) {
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

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t vi0 = v_base + wave * 2u;
    const std::uint32_t vi1 = vi0 + 1u;

    const std::size_t row0_off = (static_cast<std::size_t>(h) * v_head_dim + vi0) * 128u;
    const std::size_t row1_off = (static_cast<std::size_t>(h) * v_head_dim + vi1) * 128u;
    float* slot_ssm = ssm_state + static_cast<std::size_t>(slot) * ssm_slot_stride;
    float* s_row0 = slot_ssm + row0_off;
    float* s_row1 = slot_ssm + row1_off;
    float* snap_slot_base = ssm_snapshots != nullptr
        ? (ssm_snapshots + static_cast<std::size_t>(slot) * kGdpSnapshotSlots * ssm_slot_stride)
        : nullptr;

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
        if (snap_slot_base != nullptr && t < kGdpSnapshotSlots) {
            float* snap_base = snap_slot_base + static_cast<std::size_t>(t) * ssm_slot_stride;
            *reinterpret_cast<float4*>(snap_base + row0_off + lane * 4u) = sA;
            *reinterpret_cast<float4*>(snap_base + row1_off + lane * 4u) = sB;
        }
        __syncthreads();
    }

    *reinterpret_cast<float4*>(s_row0 + lane * 4u) = sA;
    *reinterpret_cast<float4*>(s_row1 + lane * 4u) = sB;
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
    std::uint32_t num_householder) {
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t vi = blockIdx.x;
    const std::uint32_t lane_idx = blockIdx.z;
    const std::uint32_t slot = batch_desc->lane_slot[lane_idx];
    const std::uint32_t r_start = batch_desc->lane_row_start[lane_idx];
    const std::uint32_t r_count = batch_desc->lane_row_count[lane_idx];
    const std::uint32_t lane = threadIdx.x;

    const std::size_t row_off = (static_cast<std::size_t>(h) * v_head_dim + vi) * qk_head_dim;
    float* s_row = ssm_state + static_cast<std::size_t>(slot) * ssm_slot_stride + row_off;
    float* snap_slot_base = ssm_snapshots != nullptr
        ? (ssm_snapshots + static_cast<std::size_t>(slot) * kGdpSnapshotSlots * ssm_slot_stride)
        : nullptr;
    const float q_scale = rsqrtf(static_cast<float>(qk_head_dim));
    const float l2_eps = 1e-6f;

    for (std::uint32_t t = 0u; t < r_count; ++t) {
        const std::uint32_t row = r_start + t;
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
        if (snap_slot_base != nullptr && t < kGdpSnapshotSlots) {
            float* snap_row = snap_slot_base + static_cast<std::size_t>(t) * ssm_slot_stride + row_off;
            for (std::uint32_t ki = lane; ki < qk_head_dim; ki += 32u) {
                snap_row[ki] = s_row[ki];
            }
        }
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

}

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
        hipLaunchKernelGGL(
            mistral5_gdp_conv1d_silu_k4_kernel, grid, dim3(256u), 0u, stream,
            input, weight, conv_state, conv_snapshots, output, rows, channels);
    } else {
        hipLaunchKernelGGL(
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
            const dim3 prep_grid(num_chunks, num_heads, 1u);
            hipLaunchKernelGGL(
                mistral5_gdp_prefill_wy_prep_kernel, prep_grid, dim3(128u), 0u, stream,
                q, k, v, log_decay, beta, wy_workspace, rows, num_heads, qk_head_dim, v_head_dim);
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;

            const dim3 scan_grid((v_head_dim + 7u) / 8u, num_heads, 1u);
            hipLaunchKernelGGL(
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
        hipLaunchKernelGGL(
            mistral5_gdp_decode_wave32_nh3_k128_kernel, grid, dim3(128u), 0u, stream,
            q, k, v, log_decay, beta, nullptr, nullptr, nullptr, nullptr, 0u, 0.0f,
            ssm_state, ssm_snapshots, output, rows, num_heads, v_head_dim);
        return hipGetLastError();
    }

    const dim3 grid(v_head_dim, num_heads, 1u);
    if (qk_head_dim <= 128u) {
        hipLaunchKernelGGL(
            mistral5_gdp_recurrence_k128_kernel, grid, dim3(32u), 0u, stream,
            q, k, v, log_decay, beta, ssm_state, ssm_snapshots, output,
            rows, num_heads, qk_head_dim, v_head_dim, num_householder);
    } else {
        hipLaunchKernelGGL(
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
    hipLaunchKernelGGL(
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
    hipLaunchKernelGGL(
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
    hipLaunchKernelGGL(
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
    hipLaunchKernelGGL(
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
    bf16_t* conv_snapshots) {
    if (num_lanes == 0u || channels == 0u) return hipSuccess;
    if (batch_desc == nullptr) return hipErrorInvalidValue;
    const dim3 grid((channels + 255u) / 256u, num_lanes, 1u);
    if (kernel_size == 4u) {
        hipLaunchKernelGGL(
            mistral5_gdp_conv1d_silu_k4_batched_kernel, grid, dim3(256u), 0u, stream,
            input, weight, conv_state, conv_snapshots, output, batch_desc, conv_slot_stride, channels);
    } else {
        hipLaunchKernelGGL(
            mistral5_gdp_conv1d_silu_generic_batched_kernel, grid, dim3(256u), 0u, stream,
            input, weight, conv_state, conv_snapshots, output, batch_desc, conv_slot_stride, channels, kernel_size);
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
    float* ssm_snapshots) {
    if (num_lanes == 0u || num_heads == 0u || v_head_dim == 0u) return hipSuccess;
    if (batch_desc == nullptr || num_householder != 3u || qk_head_dim != 128u || (v_head_dim % 8u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(ssm_state) % 16u) != 0u || ((ssm_slot_stride * sizeof(float)) % 16u) != 0u ||
        (ssm_snapshots != nullptr && (reinterpret_cast<std::uintptr_t>(ssm_snapshots) % 16u) != 0u)) {
        return hipErrorNotSupported;
    }
    const dim3 grid(v_head_dim / 8u, num_heads, num_lanes);
    hipLaunchKernelGGL(
        mistral5_gdp_decode_wave32_nh3_k128_batched_kernel, grid, dim3(128u), 0u, stream,
        q, k, v, nullptr, nullptr, decay_logits, beta_logits, a_log, dt_bias,
        has_lower_bound ? 1u : 0u, lower_bound, ssm_state, ssm_snapshots, output,
        batch_desc, ssm_slot_stride, num_heads, v_head_dim);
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
    float* ssm_snapshots) {
    if (num_lanes == 0u || num_heads == 0u || v_head_dim == 0u) return hipSuccess;
    if (batch_desc == nullptr) return hipErrorInvalidValue;
    if (num_householder == 3u && qk_head_dim == 128u && (v_head_dim % 8u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(ssm_state) % 16u) == 0u && ((ssm_slot_stride * sizeof(float)) % 16u) == 0u &&
        (ssm_snapshots == nullptr || (reinterpret_cast<std::uintptr_t>(ssm_snapshots) % 16u) == 0u)) {
        const dim3 grid(v_head_dim / 8u, num_heads, num_lanes);
        hipLaunchKernelGGL(
            mistral5_gdp_decode_wave32_nh3_k128_batched_kernel, grid, dim3(128u), 0u, stream,
            q, k, v, log_decay, beta, nullptr, nullptr, nullptr, nullptr, 0u, 0.0f,
            ssm_state, ssm_snapshots, output, batch_desc, ssm_slot_stride, num_heads, v_head_dim);
        return hipGetLastError();
    }
    const dim3 grid(v_head_dim, num_heads, num_lanes);
    hipLaunchKernelGGL(
        mistral5_gdp_recurrence_generic_batched_kernel, grid, dim3(32u), 0u, stream,
        q, k, v, log_decay, beta, ssm_state, ssm_snapshots, output,
        batch_desc, ssm_slot_stride, num_heads, qk_head_dim, v_head_dim, num_householder);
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
        hipLaunchKernelGGL(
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
        hipLaunchKernelGGL(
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

}
