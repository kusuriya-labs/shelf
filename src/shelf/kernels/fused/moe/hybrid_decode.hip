#include <shelf/kernels/fused/moe/hybrid_decode.h>
#include <shelf/kernels/optimized/gdn/detail/gdn_prepare_device.h>
#include <shelf/kernels/optimized/detail/rmsnorm_device.h>
#include <shelf/kernels/optimized/detail/sigmoid_device.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>

namespace shelf::kernel {
namespace {

using bf16 = __hip_bfloat16;
using namespace exl3_detail;
using namespace exl3_detail::mul24;

__device__ __forceinline__ void rotate_and_quantize(
    float value, const uint16_t* suh, int8_t* codes, float* scales) {
    __shared__ float rotated[128];
    __shared__ float peaks[4];
    const uint32_t t = threadIdx.x;
    const uint32_t g = blockIdx.x;
    const uint32_t col = g * 128u + t;
    float v = value * f16_bits_to_f32(suh[col]);
    v = fwht128_smem(v, rotated, t) * kInvSqrt128;
    float peak = fabsf(v);
    for (uint32_t off = 16u; off; off >>= 1u) peak = fmaxf(peak, __shfl_xor(peak, off, 32u));
    if ((t & 31u) == 0u) peaks[t >> 5u] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    const float scale = peak / 127.0f;
    const float q = scale > 0.0f ? fminf(fmaxf(rintf(v / scale), -128.0f), 127.0f) : 0.0f;
    codes[col] = static_cast<int8_t>(static_cast<int>(q));
    if (t == 0u) scales[g] = scale;
}

__global__ void __launch_bounds__(128) moe_hybrid_gdn_rotate(
    Exl3GdnProducer p, const uint16_t* suh, int8_t* codes, float* scales) {
    const uint32_t t = threadIdx.x;
    const uint32_t col = blockIdx.x * 128u + t;
    __shared__ __align__(16) float normalized[128];
    detail::rmsnorm_row_body<RmsNormDataType::F32, RmsNormDataType::F32, RmsNormDataType::BF16,
        RmsNormWeightLayout::PER_GROUP, RmsNormWeightMode::DIRECT>(
            p.input + blockIdx.x * 128u, p.weight, normalized, 0u, 0u, 128u, 128u, 128u, p.eps);
    __syncthreads();
    const float z = bf16_to_f32(p.gate[col]);
    const float gate = p.sigmoid_gate ? detail::sigmoid_f32(z) : detail::gdn_silu_f32(z);
    const float value = __bfloat162float(__float2bfloat16(normalized[t] * gate));
    rotate_and_quantize(value, suh, codes, scales);
}

__global__ void __launch_bounds__(128) moe_hybrid_attn_rotate(
    Exl3AttnProducer p, const uint16_t* suh, int8_t* codes, float* scales) {
    const uint32_t col = blockIdx.x * 128u + threadIdx.x;
    const float gate = detail::sigmoid_f32(bf16_to_f32(p.gate[col]));
    const float value = __bfloat162float(__float2bfloat16(p.input[col] * gate));
    rotate_and_quantize(value, suh, codes, scales);
}

__global__ void __launch_bounds__(256) moe_hybrid_norm_rotate(
    PlamoExl3ProjectionGroup a, const bf16* input, const bf16* weight, bf16* output, float eps) {
    const uint32_t t = threadIdx.x, wave = t >> 5u, lane = t & 31u;
    const uint32_t projection = blockIdx.y;
    const uint32_t g = blockIdx.x * 2u + (t >> 7u);
    const uint32_t col = g * 128u + (t & 127u);
    __shared__ float sums[8], rotated[256], peaks[8];
    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t i = t * 4u; i < 2048u; i += 1024u) {
        const auto x = detail::rms_load_bf16_x4(input + i);
        sum0 += x.x0 * x.x0;
        sum1 += x.x1 * x.x1;
        sum0 += x.x2 * x.x2;
        sum1 += x.x3 * x.x3;
    }
    float sum = detail::rms_wave_reduce_sum(sum0 + sum1);
    if (lane == 0u) sums[wave] = sum;
    __syncthreads();
    if (wave == 0u) {
        sum = detail::rms_wave_reduce_sum(lane < 8u ? sums[lane] : 0.0f);
        if (lane == 0u) sums[0] = rsqrtf(sum / 2048.f + eps);
    }
    __syncthreads();
    const bf16 x = __float2bfloat16((__bfloat162float(input[col]) * sums[0]) *
                                    (1.f + __bfloat162float(weight[col])));
    if (projection == 0u) output[col] = x;
    const auto& p = a.p[projection];
    float v = __bfloat162float(x) * f16_bits_to_f32(p.suh[col]);
    v = fwht128_smem(v, rotated + (t & 128u), t & 127u) * kInvSqrt128;
    float peak = fabsf(v);
    for (uint32_t step = 16u; step; step >>= 1u) peak = fmaxf(peak, __shfl_xor(peak, step, 32u));
    if (!lane) peaks[wave] = peak;
    __syncthreads();
    const uint32_t base = wave & ~3u;
    peak = fmaxf(fmaxf(peaks[base], peaks[base + 1u]), fmaxf(peaks[base + 2u], peaks[base + 3u]));
    const float scale = peak / 127.f;
    const float q = scale > 0.f ? fminf(fmaxf(rintf(v / scale), -128.f), 127.f) : 0.f;
    p.codes[col] = static_cast<int8_t>(static_cast<int>(q));
    if ((t & 127u) == 0u) p.scales[g] = scale;
}

__global__ void __launch_bounds__(64) moe_hybrid_attn_prep(MoeHybridAttnPrep a) {
    const bool key = blockIdx.x >= a.q_heads;
    const uint32_t head = key ? blockIdx.x - a.q_heads : blockIdx.x;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const bf16* src = key ? reinterpret_cast<const bf16*>(a.key) + head * 256u :
                            reinterpret_cast<const bf16*>(a.query_gate) + head * 512u;
    const auto* weight = reinterpret_cast<const bf16*>(key ? a.key_weight : a.query_weight);
    __shared__ __align__(16) float norm[256];
    detail::rmsnorm_row_body<RmsNormDataType::BF16, RmsNormDataType::F32, RmsNormDataType::BF16,
        RmsNormWeightLayout::PER_GROUP, RmsNormWeightMode::ONE_PLUS>(
            src, weight, norm, 0u, 0u, 256u, 256u, 256u, key ? a.key_eps : a.query_eps);
    __syncthreads();
    bf16* dst;
    if (key) {
        const auto& kv = a.kv;
        const uint32_t slot = kv.row_sequence_slots[0];
        if (slot >= kv.max_sequences) return;
        const uint32_t pos = kv.row_positions[0];
        const uint32_t logical = pos / kv.page_tokens;
        if (logical >= kv.block_table_stride) return;
        const uint32_t page = kv.block_tables[size_t(slot) * kv.block_table_stride + logical];
        if (page >= kv.num_pages) return;
        const size_t offset = size_t(kv.layer) * kv.elems_per_layer +
            size_t(page) * kv.elems_per_page + size_t(pos % kv.page_tokens) * kv.elems_per_token +
            head * 256u;
        dst = reinterpret_cast<bf16*>(a.key_pool) + offset;
        auto* vout = reinterpret_cast<bf16*>(a.value_pool) + offset;
        const auto* vin = reinterpret_cast<const bf16*>(kv.v_input) + head * 256u;
        reinterpret_cast<uint64_t*>(vout)[t] = reinterpret_cast<const uint64_t*>(vin)[t];
    } else {
        dst = reinterpret_cast<bf16*>(a.query) + head * 256u;
        auto* gate = reinterpret_cast<bf16*>(a.gate) + head * 256u;
        reinterpret_cast<uint64_t*>(gate)[t] = reinterpret_cast<const uint64_t*>(src + 256u)[t];
    }
    if (t < 32u) {
        const auto* pos = key ? a.key_positions : a.query_positions;
        const auto* freq = key ? a.key_freq : a.query_freq;
        const float factor = key ? a.key_factor : a.query_factor;
        double sn, cs;
        sincos(static_cast<double>(pos ? pos[0] : 0u) * freq[lane], &sn, &cs);
        const float c = static_cast<float>(cs) * factor, s = static_cast<float>(sn) * factor;
        const float x = norm[lane], y = norm[lane + 32u];
        dst[lane] = __float2bfloat16(__fmaf_rn(x, c, -__fmul_rn(y, s)));
        dst[lane + 32u] = __float2bfloat16(__fmaf_rn(y, c, __fmul_rn(x, s)));
    }
    for (uint32_t col = 64u + t; col < 256u; col += 64u)
        dst[col] = __float2bfloat16(norm[col]);
}

__global__ void __launch_bounds__(128) moe_hybrid_conv_silu(
    GdnConv1dArgs a, bf16* out) {
    const uint32_t c = blockIdx.x * 128u + threadIdx.x;
    const auto req = a.requests[0];
    const uint32_t slot = req.request_handle.slot;
    if (slot >= a.max_sequences || req.row_begin != 0u || req.row_count != 1u) return;
    auto* state = reinterpret_cast<bf16*>(a.conv_state) + size_t(slot) * a.conv_slot_stride +
        size_t(a.state_index) * a.conv_layer_stride + c;
    const auto* weight = reinterpret_cast<const bf16*>(a.conv_weight) + c * 4u;
    const bf16 x = reinterpret_cast<const bf16*>(a.input)[c];
    const bf16 s0 = state[0], s1 = state[a.conv_history_stride], s2 = state[2 * a.conv_history_stride];
    const float y = __bfloat162float(weight[0]) * __bfloat162float(s0) +
        __bfloat162float(weight[1]) * __bfloat162float(s1) +
        __bfloat162float(weight[2]) * __bfloat162float(s2) +
        __bfloat162float(weight[3]) * __bfloat162float(x);
    out[c] = __float2bfloat16(detail::gdn_silu_f32(y));
    state[0] = s1;
    state[a.conv_history_stride] = s2;
    state[2 * a.conv_history_stride] = x;
}

template <uint32_t kFeatures>
__global__ void __launch_bounds__(256) moe_hybrid_residual_norm(
    const bf16* x, const bf16* y, bf16* residual, const bf16* w, bf16* out, float eps) {
    __shared__ __align__(16) bf16 sum[kFeatures];
    const uint32_t t = threadIdx.x;
    for (uint32_t i = t; i < kFeatures; i += 256u) {
        const bf16 v = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(y[i]));
        sum[i] = v;
    }
    __syncthreads();
    for (uint32_t i = t; i < kFeatures; i += 256u) residual[i] = sum[i];
    detail::rmsnorm_row_body<RmsNormDataType::BF16, RmsNormDataType::BF16, RmsNormDataType::BF16,
        RmsNormWeightLayout::PER_FEATURE, RmsNormWeightMode::ONE_PLUS>(
            sum, w, out, 0u, 0u, kFeatures, kFeatures, kFeatures, eps);
}

}

hipError_t launch_moe_hybrid_conv_silu(const GdnConv1dArgs& a, bf16_t* out, hipStream_t stream) {
    if (!out || !a.input || !a.conv_state || !a.conv_weight || !a.requests ||
        (a.conv_dim != 5120u && a.conv_dim != 8192u && a.conv_dim != 10240u) ||
        a.conv_history != 3u || a.actual_rows != 1u ||
        a.num_requests != 1u || a.max_request_rows != 1u || a.row_parent || a.conv_history_store)
        return hipErrorInvalidValue;
    moe_hybrid_conv_silu<<<a.conv_dim / 128u, 128, 0, stream>>>(a, reinterpret_cast<bf16*>(out));
    return hipGetLastError();
}

hipError_t launch_moe_hybrid_residual_norm(
    const bf16_t* x, const bf16_t* y, bf16_t* residual, const bf16_t* w, bf16_t* out,
    float eps, hipStream_t stream, uint32_t features) {
    if (features == 2048u) {
        moe_hybrid_residual_norm<2048u><<<1, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(x), reinterpret_cast<const bf16*>(y),
            reinterpret_cast<bf16*>(residual), reinterpret_cast<const bf16*>(w),
            reinterpret_cast<bf16*>(out), eps);
        return hipGetLastError();
    }
    if (features == 2560u) {
        moe_hybrid_residual_norm<2560u><<<1, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(x), reinterpret_cast<const bf16*>(y),
            reinterpret_cast<bf16*>(residual), reinterpret_cast<const bf16*>(w),
            reinterpret_cast<bf16*>(out), eps);
        return hipGetLastError();
    }
    return hipErrorInvalidValue;
}

hipError_t launch_moe_hybrid_gdn_rotate(const Exl3GdnProducer& p, const uint16_t* suh,
                                     int8_t* codes, float* scales, hipStream_t stream) {
    moe_hybrid_gdn_rotate<<<32, 128, 0, stream>>>(p, suh, codes, scales);
    return hipGetLastError();
}

hipError_t launch_moe_hybrid_attn_rotate(const Exl3AttnProducer& p, const uint16_t* suh,
                                      int8_t* codes, float* scales, hipStream_t stream) {
    moe_hybrid_attn_rotate<<<32, 128, 0, stream>>>(p, suh, codes, scales);
    return hipGetLastError();
}

hipError_t launch_moe_hybrid_attn_prep(const MoeHybridAttnPrep& a, hipStream_t stream) {
    if ((a.q_heads != 12u && a.q_heads != 16u && a.q_heads != 24u) ||
        (a.kv_heads != 1u && a.kv_heads != 2u))
        return hipErrorInvalidValue;
    moe_hybrid_attn_prep<<<a.q_heads + a.kv_heads, 64u, 0, stream>>>(a);
    return hipGetLastError();
}

hipError_t launch_moe_hybrid_norm_rotate(const PlamoExl3ProjectionGroup& a,
    const bf16_t* input, const bf16_t* weight, bf16_t* output, float eps, hipStream_t stream) {
    moe_hybrid_norm_rotate<<<dim3(8u, a.count), 256u, 0, stream>>>(
        a, reinterpret_cast<const bf16*>(input), reinterpret_cast<const bf16*>(weight),
        reinterpret_cast<bf16*>(output), eps);
    return hipGetLastError();
}

}
