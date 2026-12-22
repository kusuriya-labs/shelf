#include <shelf/kernels/optimized/attention/rope.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace shelf::kernel {

namespace {

using bf16 = __hip_bfloat16;

constexpr uint32_t kRopeThreads = 256;
constexpr uint32_t kRopeMaxHalf = 128;

constexpr uint32_t kPairThreads = kRopePairBlock;
constexpr uint32_t kPairHeadDim = kRopePairHeadDim;
constexpr uint32_t kPairRotary = kRopePairRotary;
constexpr uint32_t kPairHalf = kPairRotary / 2u;

__global__ __launch_bounds__(kRopeThreads)
void rope_f32_bf16_kernel(
    const float* __restrict__ input, uint32_t input_row_stride,
    bf16* __restrict__ output, uint32_t output_row_stride,
    const uint32_t* __restrict__ positions,
    uint32_t features, uint32_t head_dim, uint32_t rotary, float theta,
    const double* __restrict__ inv_freq, float attention_factor) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t half = rotary >> 1;

    __shared__ float s_cos[kRopeMaxHalf];
    __shared__ float s_sin[kRopeMaxHalf];
    if (tid < half) {
        const uint32_t pos = positions != nullptr ? positions[row] : row;
        const double freq = inv_freq != nullptr
            ? inv_freq[tid]
            : 1.0 / pow(static_cast<double>(theta),
                        static_cast<double>(tid) / static_cast<double>(half));
        const double angle = static_cast<double>(pos) * freq;
        double sn = 0.0;
        double cs = 0.0;
        sincos(angle, &sn, &cs);
        s_cos[tid] = static_cast<float>(cs) * attention_factor;
        s_sin[tid] = static_cast<float>(sn) * attention_factor;
    }
    __syncthreads();

    const size_t in_base = static_cast<size_t>(row) * input_row_stride;
    const size_t out_base = static_cast<size_t>(row) * output_row_stride;
    for (uint32_t idx = tid; idx < features; idx += kRopeThreads) {
        const uint32_t head_col = idx % head_dim;
        const float x = input[in_base + idx];
        float y = x;
        if (head_col < rotary) {
            const uint32_t pi = head_col < half ? head_col : head_col - half;
            const uint32_t partner_col = head_col < half ? head_col + half : head_col - half;
            const float cs = s_cos[pi];
            const float sn = s_sin[pi];
            const float partner = input[in_base + (idx - head_col) + partner_col];
            y = head_col < half ? x * cs - partner * sn : x * cs + partner * sn;
        }
        output[out_base + idx] = __float2bfloat16(y);
    }
}

__global__ void rope_inv_freq_init_kernel(
    double* __restrict__ inv_freq, uint32_t half, float theta) {
    const uint32_t i = threadIdx.x;
    if (i >= half)
        return;
    const double theta_base = static_cast<double>(theta);
    inv_freq[i] = 1.0 / pow(theta_base,
                            static_cast<double>(i) / static_cast<double>(half));
}

__global__ void rope_inv_freq_f32_init_kernel(
    double* inv_freq, uint32_t half, float theta, float factor,
    float low, float high, bool yarn) {
    const uint32_t i = threadIdx.x;
    if (i >= half) return;
    const float freq = powf(theta, static_cast<float>(i) / static_cast<float>(half));
    float value = 1.0f / freq;
    if (yarn) {
        const float ramp = fminf(1.0f, fmaxf(0.0f, (static_cast<float>(i) - low) / (high - low)));
        const float mask = 1.0f - ramp;
        const float interpolation = 1.0f / (factor * freq);
        value = interpolation * (1.0f - mask) + value * mask;
    }
    inv_freq[i] = static_cast<double>(value);
}

__global__ void rope_inv_freq_yarn_init_kernel(
    double* __restrict__ inv_freq, uint32_t half, float theta,
    float factor, float original_len, float beta_fast, float beta_slow,
    uint32_t truncate) {
    const uint32_t i = threadIdx.x;
    if (i >= half)
        return;
    const double theta_base = static_cast<double>(theta);
    const double exponent_div = static_cast<double>(half);
    const double dim = static_cast<double>(half) * 2.0;
    const double f = static_cast<double>(factor);
    const double L = static_cast<double>(original_len);
    const double base = 1.0 / pow(theta_base,
                                  static_cast<double>(i) / exponent_div);
    const double pi2 = 6.283185307179586;
    const double cf = dim * log(L / (static_cast<double>(beta_fast) * pi2)) /
                      (2.0 * log(theta_base));
    const double cs = dim * log(L / (static_cast<double>(beta_slow) * pi2)) /
                      (2.0 * log(theta_base));
    const double low = truncate != 0u ? floor(cf) : cf;
    const double high = truncate != 0u ? ceil(cs) : cs;
    const double span = high - low;
    double t = (static_cast<double>(i) - low) / (span > 1e-10 ? span : 1e-10);
    t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
    inv_freq[i] = base * ((1.0 - t) + t / f);
}

__device__ __forceinline__ void rope_f32_bf16_pair_body(
    const float* __restrict__ input, uint32_t input_row_stride,
    bf16* __restrict__ output, uint32_t output_row_stride,
    const uint32_t* __restrict__ positions,
    const double* __restrict__ inv_freq,
    uint32_t features, float attention_factor) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t heads = features >> 8;
    const size_t in_base = static_cast<size_t>(row) * input_row_stride;
    const size_t out_base = static_cast<size_t>(row) * output_row_stride;

    float cos_f = 0.0f;
    float sin_f = 0.0f;
    if (tid < kPairHalf) {
        const uint32_t pos = positions != nullptr ? positions[row] : row;
        const double freq = inv_freq[tid];
        const double angle = static_cast<double>(pos) * freq;
        double sn = 0.0;
        double cs = 0.0;
        sincos(angle, &sn, &cs);
        cos_f = static_cast<float>(cs) * attention_factor;
        sin_f = static_cast<float>(sn) * attention_factor;
    }

    if (tid < kPairHalf) {
        #pragma unroll 4
        for (uint32_t head = 0; head < heads; ++head) {
            const size_t in_off = in_base + static_cast<size_t>(head) * kPairHeadDim;
            const size_t out_off = out_base + static_cast<size_t>(head) * kPairHeadDim;
            const float a = input[in_off + tid];
            const float b = input[in_off + tid + kPairHalf];
            const float y0 = __fmaf_rn(a, cos_f, -__fmul_rn(b, sin_f));
            const float y1 = __fmaf_rn(b, cos_f, __fmul_rn(a, sin_f));
            output[out_off + tid] = __float2bfloat16(y0);
            output[out_off + tid + kPairHalf] = __float2bfloat16(y1);
        }
    } else {
        const uint32_t col = kPairRotary + (tid - kPairHalf) * 2u;
        #pragma unroll 4
        for (uint32_t head = 0; head < heads; ++head) {
            const size_t in_off = in_base + static_cast<size_t>(head) * kPairHeadDim + col;
            const size_t out_off = out_base + static_cast<size_t>(head) * kPairHeadDim + col;
            const float2 x = *reinterpret_cast<const float2*>(input + in_off);
            const uint32_t packed =
                static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(x.x))) |
                (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(x.y))) << 16u);
            *reinterpret_cast<uint32_t*>(output + out_off) = packed;
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(kPairThreads)
void shelf_rope_f32_bf16_pair(::shelf::kernel::RopeF32Bf16PairArgs args) {
    rope_f32_bf16_pair_body(
        args.input, args.input_row_stride, reinterpret_cast<bf16*>(args.output),
        args.output_row_stride, args.positions, args.inv_freq, args.features,
        args.attention_factor);
}

bool rope_pair_shape_supported(
    const float* input, bf16_t* output,
    uint32_t input_row_stride, uint32_t output_row_stride,
    uint32_t features, uint32_t head_dim, uint32_t rotary_dim) {
    if (head_dim != kPairHeadDim || rotary_dim != kPairRotary)
        return false;
    if ((features & (kPairHeadDim - 1u)) != 0u)
        return false;
    if ((input_row_stride & 1u) != 0u || (output_row_stride & 1u) != 0u)
        return false;
    if ((reinterpret_cast<uintptr_t>(input) & 7u) != 0u)
        return false;
    if ((reinterpret_cast<uintptr_t>(output) & 3u) != 0u)
        return false;
    return true;
}

hipError_t launch_rope_inv_freq_init(
    double* inv_freq, uint32_t half, float theta, hipStream_t stream) {
    if (inv_freq == nullptr)
        return hipErrorInvalidValue;
    if (half == 0u || half > kRopeMaxHalf)
        return hipErrorNotSupported;
    if (theta <= 0.0f)
        return hipErrorInvalidValue;
    rope_inv_freq_init_kernel<<<1, half, 0, stream>>>(inv_freq, half, theta);
    return hipGetLastError();
}

hipError_t launch_rope_inv_freq_f32_init(
    double* inv_freq, uint32_t half, float theta, float factor,
    uint32_t original_max_position_embeddings, float beta_fast, float beta_slow,
    bool yarn, hipStream_t stream) {
    if (!inv_freq || half == 0u || half > kRopeMaxHalf || !(theta > 1.0f) ||
        (yarn && (!(factor > 1.0f) || original_max_position_embeddings == 0u ||
                  !(beta_fast > 0.0f) || !(beta_slow > 0.0f))))
        return hipErrorInvalidValue;
    const double pi2 = 6.283185307179586;
    const double scale = static_cast<double>(half) / log(static_cast<double>(theta));
    const float low = yarn ? static_cast<float>(scale * log(original_max_position_embeddings / (beta_fast * pi2))) : 0.0f;
    const float high = yarn ? static_cast<float>(scale * log(original_max_position_embeddings / (beta_slow * pi2))) : 1.0f;
    if (yarn && !(high > low)) return hipErrorInvalidValue;
    rope_inv_freq_f32_init_kernel<<<1, half, 0, stream>>>(inv_freq, half, theta, factor, low, high, yarn);
    return hipGetLastError();
}

hipError_t launch_rope_inv_freq_yarn_init(
    double* inv_freq, uint32_t half, float theta, float factor,
    uint32_t original_max_position_embeddings, float beta_fast, float beta_slow,
    bool truncate, hipStream_t stream) {
    if (inv_freq == nullptr)
        return hipErrorInvalidValue;
    if (half == 0u || half > kRopeMaxHalf)
        return hipErrorNotSupported;
    if (theta <= 0.0f)
        return hipErrorInvalidValue;
    if (!(factor > 1.0f) || !isfinite(factor))
        return hipErrorInvalidValue;
    if (original_max_position_embeddings == 0u)
        return hipErrorInvalidValue;
    if (!(beta_fast > 0.0f) || !(beta_slow > 0.0f))
        return hipErrorInvalidValue;
    rope_inv_freq_yarn_init_kernel<<<1, half, 0, stream>>>(
        inv_freq, half, theta, factor,
        static_cast<float>(original_max_position_embeddings), beta_fast, beta_slow,
        truncate ? 1u : 0u);
    return hipGetLastError();
}

namespace {
__global__ void rope_bf16_rounded_kernel(
    const bf16* in, uint32_t in_stride, bf16* out, uint32_t out_stride,
    const uint32_t* positions, uint32_t features, uint32_t head_dim,
    uint32_t rotary, float theta, const double* inv_freq, float factor) {
    const uint32_t row = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= features) return;
    const uint32_t hc = col % head_dim, half = rotary / 2u;
    const bf16* x = in + static_cast<size_t>(row) * in_stride;
    float value = __bfloat162float(x[col]);
    if (hc < rotary) {
        const uint32_t pos = positions ? positions[row] : row;
        const uint32_t rc = hc % half;
        const double freq = inv_freq ? inv_freq[rc] : 1.0 / pow(static_cast<double>(theta), static_cast<double>(rc) / half);
        const float angle = static_cast<float>(pos) * static_cast<float>(freq);
        float cs = __bfloat162float(__float2bfloat16(cosf(angle)));
        float sn = __bfloat162float(__float2bfloat16(sinf(angle)));
        cs = __bfloat162float(__float2bfloat16(cs * factor));
        sn = __bfloat162float(__float2bfloat16(sn * factor));
        const uint32_t partner = col - hc + (hc < half ? hc + half : hc - half);
        const float lhs = __bfloat162float(__float2bfloat16(value * cs));
        const float rhs = __bfloat162float(__float2bfloat16(__bfloat162float(x[partner]) * sn));
        value = hc < half ? lhs - rhs : lhs + rhs;
    }
    out[static_cast<size_t>(row) * out_stride + col] = __float2bfloat16(value);
}
}

hipError_t launch_rope_bf16_rounded(
    const bf16_t* input, uint32_t input_stride, bf16_t* output, uint32_t output_stride,
    const uint32_t* positions, uint32_t rows, uint32_t features, uint32_t head_dim,
    uint32_t rotary, float theta, const double* inv_freq, float factor, hipStream_t stream) {
    if (!input || !output || input == output || !rows || !features || !head_dim ||
        features % head_dim || !rotary || (rotary & 1u) || rotary > head_dim || rows > 65535u)
        return hipErrorInvalidValue;
    rope_bf16_rounded_kernel<<<dim3((features + 255u) / 256u, rows), 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(input), input_stride, reinterpret_cast<bf16*>(output),
        output_stride, positions, features, head_dim, rotary, theta, inv_freq, factor);
    return hipGetLastError();
}

hipError_t launch_rope_f32_bf16_generic(
    const float* input, uint32_t input_row_stride,
    bf16_t* output, uint32_t output_row_stride,
    const uint32_t* positions,
    uint32_t rows, uint32_t features, uint32_t head_dim, uint32_t rotary_dim,
    float theta, const double* inv_freq, float attention_factor,
    hipStream_t stream) {
    if (input == nullptr || output == nullptr)
        return hipErrorInvalidValue;
    if (rows == 0u || features == 0u || head_dim == 0u || features % head_dim != 0u)
        return hipErrorInvalidValue;
    if ((rotary_dim & 1u) != 0u || rotary_dim == 0u || rotary_dim > head_dim)
        return hipErrorInvalidValue;
    if (inv_freq == nullptr && theta <= 0.0f)
        return hipErrorInvalidValue;
    if (!(attention_factor > 0.0f) || !isfinite(attention_factor))
        return hipErrorInvalidValue;
    const uint32_t half = rotary_dim >> 1;
    if (half > kRopeMaxHalf)
        return hipErrorNotSupported;
    const double* table =
        (inv_freq != nullptr && half <= kRopeInvFreqTable) ? inv_freq : nullptr;
    rope_f32_bf16_kernel<<<dim3(rows), kRopeThreads, 0, stream>>>(
        input, input_row_stride, reinterpret_cast<bf16*>(output), output_row_stride,
        positions, features, head_dim, rotary_dim, theta, table, attention_factor);
    return hipGetLastError();
}

hipError_t launch_rope_f32_bf16_pair(
    const float* input, uint32_t input_row_stride,
    bf16_t* output, uint32_t output_row_stride,
    const uint32_t* positions,
    uint32_t rows, uint32_t features, uint32_t head_dim, uint32_t rotary_dim,
    float theta, const double* inv_freq, float attention_factor,
    hipStream_t stream) {
    if (input == nullptr || output == nullptr || inv_freq == nullptr)
        return hipErrorInvalidValue;
    if (rows == 0u || features == 0u || head_dim == 0u || features % head_dim != 0u)
        return hipErrorInvalidValue;
    if ((rotary_dim & 1u) != 0u || rotary_dim == 0u || rotary_dim > head_dim)
        return hipErrorInvalidValue;
    if (theta <= 0.0f)
        return hipErrorInvalidValue;
    if (!(attention_factor > 0.0f) || !isfinite(attention_factor))
        return hipErrorInvalidValue;
    if (!rope_pair_shape_supported(input, output, input_row_stride, output_row_stride,
                                   features, head_dim, rotary_dim))
        return hipErrorNotSupported;
    RopeF32Bf16PairArgs args{};
    args.input = input;
    args.input_row_stride = input_row_stride;
    args.output = output;
    args.output_row_stride = output_row_stride;
    args.positions = positions;
    args.inv_freq = inv_freq;
    args.features = features;
    args.attention_factor = attention_factor;
    shelf_rope_f32_bf16_pair<<<dim3(rows), kPairThreads, 0, stream>>>(
        args);
    return hipGetLastError();
}

hipError_t launch_rope_f32_bf16(
    const float* input, uint32_t input_row_stride,
    bf16_t* output, uint32_t output_row_stride,
    const uint32_t* positions,
    uint32_t rows, uint32_t features, uint32_t head_dim, uint32_t rotary_dim,
    float theta, const double* inv_freq, float attention_factor,
    hipStream_t stream) {
    if (input == nullptr || output == nullptr)
        return hipErrorInvalidValue;
    if (rows == 0u || features == 0u || head_dim == 0u || features % head_dim != 0u)
        return hipErrorInvalidValue;
    if ((rotary_dim & 1u) != 0u || rotary_dim == 0u || rotary_dim > head_dim)
        return hipErrorInvalidValue;
    if (inv_freq == nullptr && theta <= 0.0f)
        return hipErrorInvalidValue;
    if (!(attention_factor > 0.0f) || !isfinite(attention_factor))
        return hipErrorInvalidValue;
    if (inv_freq != nullptr &&
        rope_pair_shape_supported(input, output, input_row_stride, output_row_stride,
                                  features, head_dim, rotary_dim)) {
        RopeF32Bf16PairArgs pargs{};
        pargs.input = input;
        pargs.input_row_stride = input_row_stride;
        pargs.output = output;
        pargs.output_row_stride = output_row_stride;
        pargs.positions = positions;
        pargs.inv_freq = inv_freq;
        pargs.features = features;
        pargs.attention_factor = attention_factor;
        shelf_rope_f32_bf16_pair<<<dim3(rows), kPairThreads, 0, stream>>>(
            pargs);
        return hipGetLastError();
    }
    const uint32_t half = rotary_dim >> 1;
    if (half > kRopeMaxHalf)
        return hipErrorNotSupported;
    const double* table =
        (inv_freq != nullptr && half <= kRopeInvFreqTable) ? inv_freq : nullptr;
    rope_f32_bf16_kernel<<<dim3(rows), kRopeThreads, 0, stream>>>(
        input, input_row_stride, reinterpret_cast<bf16*>(output), output_row_stride,
        positions, features, head_dim, rotary_dim, theta, table, attention_factor);
    return hipGetLastError();
}

namespace {

__device__ __forceinline__ uint32_t mrope_interleaved_pos(
    const uint32_t* __restrict__ mrope_pos_3d,
    uint32_t row, uint32_t rows, uint32_t pair_idx,
    uint32_t sec_h, uint32_t sec_w) {
    uint32_t axis = 0u;
    const uint32_t rem = pair_idx % 3u;
    if (rem == 1u && pair_idx < sec_h * 3u) axis = 1u;
    else if (rem == 2u && pair_idx < sec_w * 3u) axis = 2u;
    return mrope_pos_3d[static_cast<size_t>(axis) * rows + row];
}

__global__ __launch_bounds__(kRopeThreads)
void mrope_interleaved_f32_bf16_kernel(
    const float* __restrict__ input, uint32_t input_row_stride,
    bf16* __restrict__ output, uint32_t output_row_stride,
    const uint32_t* __restrict__ mrope_pos_3d,
    uint32_t sec_h, uint32_t sec_w,
    uint32_t rows, uint32_t features, uint32_t head_dim, uint32_t rotary, float theta,
    const double* __restrict__ inv_freq, float attention_factor) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t half = rotary >> 1;

    __shared__ float s_cos[kRopeMaxHalf];
    __shared__ float s_sin[kRopeMaxHalf];
    if (tid < half) {
        const uint32_t pos = mrope_interleaved_pos(mrope_pos_3d, row, rows, tid, sec_h, sec_w);
        const double freq = inv_freq != nullptr
            ? inv_freq[tid]
            : 1.0 / pow(static_cast<double>(theta),
                        static_cast<double>(tid) / static_cast<double>(half));
        const double angle = static_cast<double>(pos) * freq;
        double sn = 0.0;
        double cs = 0.0;
        sincos(angle, &sn, &cs);
        s_cos[tid] = static_cast<float>(cs) * attention_factor;
        s_sin[tid] = static_cast<float>(sn) * attention_factor;
    }
    __syncthreads();

    const size_t in_base = static_cast<size_t>(row) * input_row_stride;
    const size_t out_base = static_cast<size_t>(row) * output_row_stride;
    for (uint32_t idx = tid; idx < features; idx += kRopeThreads) {
        const uint32_t head_col = idx % head_dim;
        const float x = input[in_base + idx];
        float y = x;
        if (head_col < rotary) {
            const uint32_t pi = head_col < half ? head_col : head_col - half;
            const uint32_t partner_col = head_col < half ? head_col + half : head_col - half;
            const float cs = s_cos[pi];
            const float sn = s_sin[pi];
            const float partner = input[in_base + (idx - head_col) + partner_col];
            y = head_col < half ? x * cs - partner * sn : x * cs + partner * sn;
        }
        output[out_base + idx] = __float2bfloat16(y);
    }
}

__global__ __launch_bounds__(kRopeThreads)
void mrope_interleaved_bf16_rounded_kernel(
    const bf16* __restrict__ in, uint32_t in_stride,
    bf16* __restrict__ out, uint32_t out_stride,
    const uint32_t* __restrict__ mrope_pos_3d,
    uint32_t sec_h, uint32_t sec_w,
    uint32_t rows, uint32_t features, uint32_t head_dim, uint32_t rotary, float theta,
    const double* __restrict__ inv_freq, float factor) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t half = rotary >> 1;

    __shared__ float s_cos[kRopeMaxHalf];
    __shared__ float s_sin[kRopeMaxHalf];
    if (tid < half) {
        const uint32_t pos = mrope_interleaved_pos(mrope_pos_3d, row, rows, tid, sec_h, sec_w);
        const double freq = inv_freq != nullptr
            ? inv_freq[tid]
            : 1.0 / pow(static_cast<double>(theta),
                        static_cast<double>(tid) / static_cast<double>(half));
        const float angle = static_cast<float>(pos) * static_cast<float>(freq);
        float cs = __bfloat162float(__float2bfloat16(cosf(angle)));
        float sn = __bfloat162float(__float2bfloat16(sinf(angle)));
        s_cos[tid] = __bfloat162float(__float2bfloat16(cs * factor));
        s_sin[tid] = __bfloat162float(__float2bfloat16(sn * factor));
    }
    __syncthreads();

    const bf16* x = in + static_cast<size_t>(row) * in_stride;
    bf16* dst = out + static_cast<size_t>(row) * out_stride;
    for (uint32_t col = tid; col < features; col += kRopeThreads) {
        const uint32_t hc = col % head_dim;
        float value = __bfloat162float(x[col]);
        if (hc < rotary) {
            const uint32_t rc = hc % half;
            const uint32_t partner = col - hc + (hc < half ? hc + half : hc - half);
            const float lhs = __bfloat162float(__float2bfloat16(value * s_cos[rc]));
            const float rhs = __bfloat162float(__float2bfloat16(__bfloat162float(x[partner]) * s_sin[rc]));
            value = hc < half ? lhs - rhs : lhs + rhs;
        }
        dst[col] = __float2bfloat16(value);
    }
}

}  // namespace

hipError_t launch_mrope_interleaved_f32_bf16(
    const float* input, uint32_t input_row_stride,
    bf16_t* output, uint32_t output_row_stride,
    const uint32_t* mrope_pos_3d,
    uint32_t sec_h, uint32_t sec_w,
    uint32_t rows, uint32_t features, uint32_t head_dim, uint32_t rotary_dim,
    float theta, const double* inv_freq, float attention_factor,
    hipStream_t stream) {
    if (input == nullptr || output == nullptr || mrope_pos_3d == nullptr)
        return hipErrorInvalidValue;
    if (rows == 0u || features == 0u || head_dim == 0u || features % head_dim != 0u)
        return hipErrorInvalidValue;
    if ((rotary_dim & 1u) != 0u || rotary_dim == 0u || rotary_dim > head_dim)
        return hipErrorInvalidValue;
    if (inv_freq == nullptr && theta <= 0.0f)
        return hipErrorInvalidValue;
    if (!(attention_factor > 0.0f) || !isfinite(attention_factor))
        return hipErrorInvalidValue;
    const uint32_t half = rotary_dim >> 1;
    if (half > kRopeMaxHalf)
        return hipErrorNotSupported;
    const double* table =
        (inv_freq != nullptr && half <= kRopeInvFreqTable) ? inv_freq : nullptr;
    mrope_interleaved_f32_bf16_kernel<<<dim3(rows), kRopeThreads, 0, stream>>>(
        input, input_row_stride, reinterpret_cast<bf16*>(output), output_row_stride,
        mrope_pos_3d, sec_h, sec_w, rows, features, head_dim, rotary_dim, theta,
        table, attention_factor);
    return hipGetLastError();
}

hipError_t launch_mrope_interleaved_bf16_rounded(
    const bf16_t* input, uint32_t input_row_stride,
    bf16_t* output, uint32_t output_row_stride,
    const uint32_t* mrope_pos_3d,
    uint32_t sec_h, uint32_t sec_w,
    uint32_t rows, uint32_t features, uint32_t head_dim, uint32_t rotary_dim,
    float theta, const double* inv_freq, float attention_factor,
    hipStream_t stream) {
    if (input == nullptr || output == nullptr || mrope_pos_3d == nullptr)
        return hipErrorInvalidValue;
    if (rows == 0u || features == 0u || head_dim == 0u || features % head_dim != 0u)
        return hipErrorInvalidValue;
    if ((rotary_dim & 1u) != 0u || rotary_dim == 0u || rotary_dim > head_dim)
        return hipErrorInvalidValue;
    if (inv_freq == nullptr && theta <= 0.0f)
        return hipErrorInvalidValue;
    if (!(attention_factor > 0.0f) || !isfinite(attention_factor))
        return hipErrorInvalidValue;
    const uint32_t half = rotary_dim >> 1;
    if (half > kRopeMaxHalf)
        return hipErrorNotSupported;
    const double* table =
        (inv_freq != nullptr && half <= kRopeInvFreqTable) ? inv_freq : nullptr;
    mrope_interleaved_bf16_rounded_kernel<<<dim3(rows), kRopeThreads, 0, stream>>>(
        reinterpret_cast<const bf16*>(input), input_row_stride,
        reinterpret_cast<bf16*>(output), output_row_stride,
        mrope_pos_3d, sec_h, sec_w, rows, features, head_dim, rotary_dim, theta,
        table, attention_factor);
    return hipGetLastError();
}

namespace {

template <bool kApplyRope>
__global__ __launch_bounds__(256)
void weightless_qk_norm_rope_d128_bf16_kernel(
    const bf16* __restrict__ q_in, uint32_t q_in_stride,
    bf16* __restrict__ q_out, uint32_t q_out_stride, uint32_t q_heads,
    const bf16* __restrict__ k_in, uint32_t k_in_stride,
    bf16* __restrict__ k_out, uint32_t k_out_stride, uint32_t total_heads,
    const uint32_t* __restrict__ positions, float eps,
    float theta, const double* __restrict__ inv_freq, float attention_factor) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ float s_cos[64];
    __shared__ float s_sin[64];
    if constexpr (kApplyRope) {
        if (tid < 64u) {
            constexpr double kInvTwoPi = 0.15915494309189533577;
            constexpr double kTwoPi = 6.28318530717958647692;
            const uint32_t pos = positions != nullptr ? positions[row] : row;
            const double freq = inv_freq != nullptr
                ? inv_freq[tid]
                : 1.0 / pow(static_cast<double>(theta), static_cast<double>(tid) * (1.0 / 64.0));
            double angle = static_cast<double>(pos) * freq;
            angle -= floor(angle * kInvTwoPi) * kTwoPi;
            float snf = 0.0f;
            float csf = 0.0f;
            __sincosf(static_cast<float>(angle), &snf, &csf);
            s_cos[tid] = csf * attention_factor;
            s_sin[tid] = snf * attention_factor;
        }
        __syncthreads();
    }

    const float c0 = kApplyRope ? s_cos[lane] : 1.0f;
    const float s0 = kApplyRope ? s_sin[lane] : 0.0f;
    const float c1 = kApplyRope ? s_cos[lane + 32u] : 1.0f;
    const float s1 = kApplyRope ? s_sin[lane + 32u] : 0.0f;

    const bf16* const q_in_base = q_in + static_cast<size_t>(row) * q_in_stride;
    bf16* const q_out_base = q_out + static_cast<size_t>(row) * q_out_stride;
    const bf16* const k_in_base = k_in + static_cast<size_t>(row) * k_in_stride;
    bf16* const k_out_base = k_out + static_cast<size_t>(row) * k_out_stride;

    for (uint32_t h_idx = wave; h_idx < total_heads; h_idx += 8u) {
        const bool is_q = h_idx < q_heads;
        const uint32_t head = is_q ? h_idx : (h_idx - q_heads);
        const bf16* const in_row = (is_q ? q_in_base : k_in_base) + static_cast<size_t>(head) * 128u;
        bf16* const out_row = (is_q ? q_out_base : k_out_base) + static_cast<size_t>(head) * 128u;

        const float x0 = __bfloat162float(in_row[lane]);
        const float x1 = __bfloat162float(in_row[lane + 32u]);
        const float x2 = __bfloat162float(in_row[lane + 64u]);
        const float x3 = __bfloat162float(in_row[lane + 96u]);

        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss += __shfl_xor(ss, 16u);
        ss += __shfl_xor(ss, 8u);
        ss += __shfl_xor(ss, 4u);
        ss += __shfl_xor(ss, 2u);
        ss += __shfl_xor(ss, 1u);

        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const float n0 = x0 * inv_rms;
        const float n1 = x1 * inv_rms;
        const float n2 = x2 * inv_rms;
        const float n3 = x3 * inv_rms;

        if constexpr (kApplyRope) {
            out_row[lane] = __float2bfloat16(n0 * c0 - n2 * s0);
            out_row[lane + 32u] = __float2bfloat16(n1 * c1 - n3 * s1);
            out_row[lane + 64u] = __float2bfloat16(n2 * c0 + n0 * s0);
            out_row[lane + 96u] = __float2bfloat16(n3 * c1 + n1 * s1);
        } else {
            out_row[lane] = __float2bfloat16(n0);
            out_row[lane + 32u] = __float2bfloat16(n1);
            out_row[lane + 64u] = __float2bfloat16(n2);
            out_row[lane + 96u] = __float2bfloat16(n3);
        }
    }
}

}

hipError_t launch_weightless_qk_norm_rope_d128_bf16(
    const bf16_t* q_in, uint32_t q_in_stride,
    bf16_t* q_out, uint32_t q_out_stride, uint32_t q_heads,
    const bf16_t* k_in, uint32_t k_in_stride,
    bf16_t* k_out, uint32_t k_out_stride, uint32_t kv_heads,
    const uint32_t* positions, uint32_t rows, float eps,
    bool apply_rope, float theta, const double* inv_freq,
    float attention_factor, hipStream_t stream) {
    if (q_in == nullptr || q_out == nullptr || k_in == nullptr || k_out == nullptr)
        return hipErrorInvalidValue;
    if (rows == 0u || rows > 65535u || q_heads == 0u || kv_heads == 0u)
        return hipErrorInvalidValue;
    if (apply_rope && inv_freq == nullptr && theta <= 0.0f)
        return hipErrorInvalidValue;
    const uint32_t total_heads = q_heads + kv_heads;
    if (apply_rope) {
        weightless_qk_norm_rope_d128_bf16_kernel<true><<<rows, 256u, 0, stream>>>(
            reinterpret_cast<const bf16*>(q_in), q_in_stride,
            reinterpret_cast<bf16*>(q_out), q_out_stride, q_heads,
            reinterpret_cast<const bf16*>(k_in), k_in_stride,
            reinterpret_cast<bf16*>(k_out), k_out_stride, total_heads,
            positions, eps, theta, inv_freq, attention_factor);
    } else {
        weightless_qk_norm_rope_d128_bf16_kernel<false><<<rows, 256u, 0, stream>>>(
            reinterpret_cast<const bf16*>(q_in), q_in_stride,
            reinterpret_cast<bf16*>(q_out), q_out_stride, q_heads,
            reinterpret_cast<const bf16*>(k_in), k_in_stride,
            reinterpret_cast<bf16*>(k_out), k_out_stride, total_heads,
            positions, eps, theta, inv_freq, attention_factor);
    }
    return hipGetLastError();
}

}  // namespace shelf::kernel
