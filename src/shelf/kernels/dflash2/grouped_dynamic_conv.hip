#include <shelf/kernels/dflash2/grouped_dynamic_conv.h>
#include <shelf/kernels/optimized/detail/vector_io.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

using namespace ::shelf::kernel::detail;
constexpr uint32_t kDynamicConvThreads = 256u;
constexpr uint32_t kDynamicConvFinishThreads = 512u;
constexpr uint32_t kDynamicConvLdsMaxU2 = 2048u;

namespace {

__device__ __forceinline__ float round_to_bf16_f32(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        u = ((u & 0x007FFFFFu) != 0u) ? 0x7FC00000u : (u & 0xFF800000u);
        return __uint_as_float(u);
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float bf16_bits_to_f32_fast(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits_fast(float x) {
    return __bfloat16_as_ushort(f32_to_bf16(x));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    return static_cast<uint32_t>(f32_to_bf16_bits_fast(a)) |
           (static_cast<uint32_t>(f32_to_bf16_bits_fast(b)) << 16u);
}

__device__ __forceinline__ float conv_step_elem(
    float v0f, float b0f, float d0f, bool has_prev, float v1f, float b1f, float d1f) {
    const float t0 = round_to_bf16_f32(b0f * v0f);
    float acc = round_to_bf16_f32(t0 + d0f * v0f);
    if (has_prev) {
        const float t1 = round_to_bf16_f32(b1f * v1f);
        const float o1 = round_to_bf16_f32(acc + t1);
        acc = round_to_bf16_f32(o1 + d1f * v1f);
    }
    return acc;
}

__global__ __launch_bounds__(256) void grouped_dynamic_conv_vec4_kernel(
    const bf16* __restrict__ input,
    const bf16* __restrict__ dynamic,
    const bf16* __restrict__ base_kernel,
    bf16* __restrict__ output,
    const uint32_t* __restrict__ row_has_prev,
    uint32_t rows,
    uint32_t hidden4,
    uint32_t groups,
    uint32_t group_size4,
    uint32_t group_shift4,
    uint32_t phase) {
    const uint32_t row = blockIdx.y;
    const uint32_t f4 = blockIdx.x * kDynamicConvThreads + threadIdx.x;
    if (row >= rows || f4 >= hidden4) return;

    const uint32_t hidden = hidden4 << 2u;
    const uint32_t phase_stride = kDFlash2ConvKernelSize * groups;
    const uint32_t row_stride = kDFlash2ConvKernelSize * phase_stride;
    const uint32_t group = (group_shift4 != 0xFFFFFFFFu) ? (f4 >> group_shift4) : (f4 / group_size4);

    const uint2* base0_u2 = reinterpret_cast<const uint2*>(
        base_kernel + static_cast<std::size_t>(phase) * 2u * hidden);
    const uint2* base1_u2 = base0_u2 + hidden4;
    const bf16* dyn = dynamic + static_cast<std::size_t>(row) * row_stride +
                      static_cast<std::size_t>(phase) * phase_stride + group;
    const float d0f = bf16_to_f32(dyn[0]);
    const uint2 v0_u2 = reinterpret_cast<const uint2*>(input)[static_cast<std::size_t>(row) * hidden4 + f4];
    const uint2 b0_u2 = base0_u2[f4];

    const bool has_prev = row != 0u && (!row_has_prev || row_has_prev[row] != 0u);
    uint2 v1_u2 = make_uint2(0u, 0u);
    uint2 b1_u2 = make_uint2(0u, 0u);
    float d1f = 0.0f;
    if (has_prev) {
        v1_u2 = reinterpret_cast<const uint2*>(input)[static_cast<std::size_t>(row - 1u) * hidden4 + f4];
        b1_u2 = base1_u2[f4];
        d1f = bf16_to_f32(dyn[groups]);
    }

    const float c0 = conv_step_elem(
        bf16_bits_to_f32_fast(static_cast<uint16_t>(v0_u2.x & 0xFFFFu)),
        bf16_bits_to_f32_fast(static_cast<uint16_t>(b0_u2.x & 0xFFFFu)), d0f, has_prev,
        bf16_bits_to_f32_fast(static_cast<uint16_t>(v1_u2.x & 0xFFFFu)),
        bf16_bits_to_f32_fast(static_cast<uint16_t>(b1_u2.x & 0xFFFFu)), d1f);
    const float c1 = conv_step_elem(
        bf16_bits_to_f32_fast(static_cast<uint16_t>(v0_u2.x >> 16u)),
        bf16_bits_to_f32_fast(static_cast<uint16_t>(b0_u2.x >> 16u)), d0f, has_prev,
        bf16_bits_to_f32_fast(static_cast<uint16_t>(v1_u2.x >> 16u)),
        bf16_bits_to_f32_fast(static_cast<uint16_t>(b1_u2.x >> 16u)), d1f);
    const float c2 = conv_step_elem(
        bf16_bits_to_f32_fast(static_cast<uint16_t>(v0_u2.y & 0xFFFFu)),
        bf16_bits_to_f32_fast(static_cast<uint16_t>(b0_u2.y & 0xFFFFu)), d0f, has_prev,
        bf16_bits_to_f32_fast(static_cast<uint16_t>(v1_u2.y & 0xFFFFu)),
        bf16_bits_to_f32_fast(static_cast<uint16_t>(b1_u2.y & 0xFFFFu)), d1f);
    const float c3 = conv_step_elem(
        bf16_bits_to_f32_fast(static_cast<uint16_t>(v0_u2.y >> 16u)),
        bf16_bits_to_f32_fast(static_cast<uint16_t>(b0_u2.y >> 16u)), d0f, has_prev,
        bf16_bits_to_f32_fast(static_cast<uint16_t>(v1_u2.y >> 16u)),
        bf16_bits_to_f32_fast(static_cast<uint16_t>(b1_u2.y >> 16u)), d1f);

    reinterpret_cast<uint2*>(output)[static_cast<std::size_t>(row) * hidden4 + f4] =
        make_uint2(pack_bf16x2(c0, c1), pack_bf16x2(c2, c3));
}

__global__ __launch_bounds__(512) void conv_finish_residual_rmsnorm_vec4_kernel(
    const bf16* __restrict__ input,
    const bf16* __restrict__ dynamic,
    const bf16* __restrict__ base_kernel,
    const bf16* __restrict__ residual_in,
    bf16* __restrict__ residual_out,
    const bf16* __restrict__ norm_weight,
    bf16* __restrict__ norm_out,
    const uint32_t* __restrict__ row_has_prev,
    uint32_t rows,
    uint32_t hidden4,
    uint32_t groups,
    uint32_t group_size4,
    uint32_t group_shift4,
    float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    const uint32_t hidden = hidden4 << 2u;
    const uint32_t phase = 1u;
    const uint32_t phase_stride = kDFlash2ConvKernelSize * groups;
    const uint32_t row_stride = kDFlash2ConvKernelSize * phase_stride;
    const uint2* base0_u2 = reinterpret_cast<const uint2*>(
        base_kernel + static_cast<std::size_t>(phase) * 2u * hidden);
    const uint2* base1_u2 = base0_u2 + hidden4;
    const bf16* dyn_row = dynamic + static_cast<std::size_t>(row) * row_stride +
                          static_cast<std::size_t>(phase) * phase_stride;
    const bool has_prev = row != 0u && (!row_has_prev || row_has_prev[row] != 0u);
    const std::size_t row_u2_off = static_cast<std::size_t>(row) * hidden4;
    const std::size_t prev_u2_off = has_prev ? (static_cast<std::size_t>(row - 1u) * hidden4) : 0u;
    const uint2* in_u2 = reinterpret_cast<const uint2*>(input);
    const uint2* res_in_u2 = reinterpret_cast<const uint2*>(residual_in);
    uint2* res_out_u2 = reinterpret_cast<uint2*>(residual_out);
    const bool do_norm = (norm_weight != nullptr && norm_out != nullptr);
    const bool use_lds = do_norm && (hidden4 <= kDynamicConvLdsMaxU2);

    __shared__ uint2 s_res[kDynamicConvLdsMaxU2];
    __shared__ float warp_sums[kDynamicConvFinishThreads / 32u];

    float sum = 0.0f;
    for (uint32_t f4 = tid; f4 < hidden4; f4 += kDynamicConvFinishThreads) {
        const uint32_t group =
            (group_shift4 != 0xFFFFFFFFu) ? (f4 >> group_shift4) : (f4 / group_size4);
        const float d0f = bf16_to_f32(dyn_row[group]);
        const uint2 v0_u2 = in_u2[row_u2_off + f4];
        const uint2 b0_u2 = base0_u2[f4];
        const uint2 r_u2 = res_in_u2[row_u2_off + f4];

        uint2 v1_u2 = make_uint2(0u, 0u);
        uint2 b1_u2 = make_uint2(0u, 0u);
        float d1f = 0.0f;
        if (has_prev) {
            v1_u2 = in_u2[prev_u2_off + f4];
            b1_u2 = base1_u2[f4];
            d1f = bf16_to_f32(dyn_row[groups + group]);
        }

        auto lane_res = [&](uint16_t v0b, uint16_t b0b, uint16_t v1b, uint16_t b1b,
                            uint16_t rb) -> uint16_t {
            const float c = conv_step_elem(
                bf16_bits_to_f32_fast(v0b), bf16_bits_to_f32_fast(b0b), d0f,
                has_prev, bf16_bits_to_f32_fast(v1b), bf16_bits_to_f32_fast(b1b), d1f);
            const float cb = bf16_bits_to_f32_fast(f32_to_bf16_bits_fast(c));
            const uint16_t outb = f32_to_bf16_bits_fast(bf16_bits_to_f32_fast(rb) + cb);
            if (do_norm) {
                const float rf = bf16_bits_to_f32_fast(outb);
                sum += rf * rf;
            }
            return outb;
        };

        const uint16_t o0 = lane_res(
            static_cast<uint16_t>(v0_u2.x & 0xFFFFu), static_cast<uint16_t>(b0_u2.x & 0xFFFFu),
            static_cast<uint16_t>(v1_u2.x & 0xFFFFu), static_cast<uint16_t>(b1_u2.x & 0xFFFFu),
            static_cast<uint16_t>(r_u2.x & 0xFFFFu));
        const uint16_t o1 = lane_res(
            static_cast<uint16_t>(v0_u2.x >> 16u), static_cast<uint16_t>(b0_u2.x >> 16u),
            static_cast<uint16_t>(v1_u2.x >> 16u), static_cast<uint16_t>(b1_u2.x >> 16u),
            static_cast<uint16_t>(r_u2.x >> 16u));
        const uint16_t o2 = lane_res(
            static_cast<uint16_t>(v0_u2.y & 0xFFFFu), static_cast<uint16_t>(b0_u2.y & 0xFFFFu),
            static_cast<uint16_t>(v1_u2.y & 0xFFFFu), static_cast<uint16_t>(b1_u2.y & 0xFFFFu),
            static_cast<uint16_t>(r_u2.y & 0xFFFFu));
        const uint16_t o3 = lane_res(
            static_cast<uint16_t>(v0_u2.y >> 16u), static_cast<uint16_t>(b0_u2.y >> 16u),
            static_cast<uint16_t>(v1_u2.y >> 16u), static_cast<uint16_t>(b1_u2.y >> 16u),
            static_cast<uint16_t>(r_u2.y >> 16u));

        const uint2 out_u2 = make_uint2(
            static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16u),
            static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16u));
        res_out_u2[row_u2_off + f4] = out_u2;
        if (use_lds) {
            s_res[f4] = out_u2;
        }
    }
    if (!do_norm) return;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0u) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < kDynamicConvFinishThreads / 32u; ++w) total += warp_sums[w];
    const float inv = rsqrtf(total / static_cast<float>(hidden) + eps);

    const uint2* nw_u2 = reinterpret_cast<const uint2*>(norm_weight);
    uint2* no_u2 = reinterpret_cast<uint2*>(norm_out);
    for (uint32_t f4 = tid; f4 < hidden4; f4 += kDynamicConvFinishThreads) {
        const uint2 r_u2 = use_lds ? s_res[f4] : res_out_u2[row_u2_off + f4];
        const uint2 w_u2 = nw_u2[f4];
        auto norm_lane = [&](uint16_t rb, uint16_t wb) -> uint16_t {
            const float nr = bf16_bits_to_f32_fast(
                __bfloat16_as_ushort(__float2bfloat16(bf16_bits_to_f32_fast(rb) * inv)));
            return __bfloat16_as_ushort(__float2bfloat16(bf16_bits_to_f32_fast(wb) * nr));
        };
        const uint16_t n0 = norm_lane(
            static_cast<uint16_t>(r_u2.x & 0xFFFFu), static_cast<uint16_t>(w_u2.x & 0xFFFFu));
        const uint16_t n1 = norm_lane(
            static_cast<uint16_t>(r_u2.x >> 16u), static_cast<uint16_t>(w_u2.x >> 16u));
        const uint16_t n2 = norm_lane(
            static_cast<uint16_t>(r_u2.y & 0xFFFFu), static_cast<uint16_t>(w_u2.y & 0xFFFFu));
        const uint16_t n3 = norm_lane(
            static_cast<uint16_t>(r_u2.y >> 16u), static_cast<uint16_t>(w_u2.y >> 16u));
        no_u2[row_u2_off + f4] = make_uint2(
            static_cast<uint32_t>(n0) | (static_cast<uint32_t>(n1) << 16u),
            static_cast<uint32_t>(n2) | (static_cast<uint32_t>(n3) << 16u));
    }
}

uint32_t exact_pow2_shift(uint32_t v) noexcept {
    if (v == 0u || (v & (v - 1u)) != 0u) return 0xFFFFFFFFu;
    uint32_t s = 0u;
    while ((v >> s) > 1u) ++s;
    return s;
}

bool ptr_aligned8(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 7u) == 0u;
}

__global__ void grouped_dynamic_conv_kernel(
    const bf16* input,
    const bf16* dynamic,
    const bf16* base_kernel,
    bf16* output,
    const uint32_t* row_has_prev,
    uint32_t rows,
    uint32_t hidden,
    uint32_t groups,
    uint32_t group_size,
    uint32_t phase) {
    const uint32_t total = rows * hidden;
    const uint32_t phase_stride = kDFlash2ConvKernelSize * groups;
    const uint32_t row_stride = kDFlash2ConvKernelSize * phase_stride;
    const bf16* base_phase = base_kernel + static_cast<std::size_t>(phase) * 2u * hidden;

    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += gridDim.x * blockDim.x) {
        const uint32_t row = i / hidden;
        const uint32_t f = i % hidden;
        const uint32_t group = f / group_size;
        const bf16* dyn = dynamic + static_cast<std::size_t>(row) * row_stride +
                          static_cast<std::size_t>(phase) * phase_stride + group;

        const bf16 v0 = input[static_cast<std::size_t>(row) * hidden + f];
        const float v0f = bf16_to_f32(v0);
        const float t0 = round_to_bf16_f32(bf16_to_f32(base_phase[f]) * v0f);
        const float o0 = round_to_bf16_f32(t0 + bf16_to_f32(dyn[0]) * v0f);
        float acc = o0;
        const bool has_prev = row != 0u && (!row_has_prev || row_has_prev[row] != 0u);
        if (has_prev) {
            const bf16 v1 = input[static_cast<std::size_t>(row - 1u) * hidden + f];
            const float v1f = bf16_to_f32(v1);
            const float t1 = round_to_bf16_f32(bf16_to_f32(base_phase[hidden + f]) * v1f);
            const float o1 = round_to_bf16_f32(acc + t1);
            acc = round_to_bf16_f32(o1 + bf16_to_f32(dyn[groups]) * v1f);
        }
        output[i] = f32_to_bf16(acc);
    }
}

__global__ void conv_finish_residual_rmsnorm_kernel(
    const bf16* input,
    const bf16* dynamic,
    const bf16* base_kernel,
    const bf16* residual_in,
    bf16* residual_out,
    const bf16* norm_weight,
    bf16* norm_out,
    const uint32_t* row_has_prev,
    uint32_t rows,
    uint32_t hidden,
    uint32_t groups,
    uint32_t group_size,
    float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    const uint32_t phase = 1u;
    const uint32_t phase_stride = kDFlash2ConvKernelSize * groups;
    const uint32_t row_stride = kDFlash2ConvKernelSize * phase_stride;
    const bf16* base_phase = base_kernel + static_cast<std::size_t>(phase) * 2u * hidden;
    const bf16* dyn_row = dynamic + static_cast<std::size_t>(row) * row_stride +
                          static_cast<std::size_t>(phase) * phase_stride;
    const bool has_prev = row != 0u && (!row_has_prev || row_has_prev[row] != 0u);
    const std::size_t row_off = static_cast<std::size_t>(row) * hidden;
    const std::size_t prev_off = has_prev ? (static_cast<std::size_t>(row - 1u) * hidden) : 0u;
    const bool do_norm = (norm_weight != nullptr && norm_out != nullptr);

    float sum = 0.0f;
    for (uint32_t f = tid; f < hidden; f += kDynamicConvThreads) {
        const uint32_t group = f / group_size;
        const float v0f = bf16_to_f32(input[row_off + f]);
        const float t0 = round_to_bf16_f32(bf16_to_f32(base_phase[f]) * v0f);
        float acc = round_to_bf16_f32(t0 + bf16_to_f32(dyn_row[group]) * v0f);
        if (has_prev) {
            const float v1f = bf16_to_f32(input[prev_off + f]);
            const float t1 = round_to_bf16_f32(bf16_to_f32(base_phase[hidden + f]) * v1f);
            const float o1 = round_to_bf16_f32(acc + t1);
            acc = round_to_bf16_f32(o1 + bf16_to_f32(dyn_row[groups + group]) * v1f);
        }
        const bf16 conv_b = f32_to_bf16(acc);
        const bf16 res_b = f32_to_bf16(bf16_to_f32(residual_in[row_off + f]) + bf16_to_f32(conv_b));
        residual_out[row_off + f] = res_b;
        if (do_norm) {
            const float rf = bf16_to_f32(res_b);
            sum += rf * rf;
        }
    }
    if (!do_norm) return;

    __shared__ float warp_sums[kDynamicConvThreads / 32u];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0u) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < kDynamicConvThreads / 32u; ++w) total += warp_sums[w];
    const float inv = rsqrtf(total / static_cast<float>(hidden) + eps);
    for (uint32_t f = tid; f < hidden; f += kDynamicConvThreads) {
        const float rf = bf16_to_f32(residual_out[row_off + f]);
        const float norm_r = __bfloat162float(__float2bfloat16(rf * inv));
        norm_out[row_off + f] = __float2bfloat16(bf16_to_f32(norm_weight[f]) * norm_r);
    }
}

}  // namespace

hipError_t launch_dflash2_grouped_dynamic_conv(
    const bf16_t* input,
    const bf16_t* dynamic,
    const bf16_t* base_kernel,
    bf16_t* output,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t group_size,
    uint32_t phase,
    hipStream_t stream) {
    return launch_dflash2_grouped_dynamic_conv_rows(input, dynamic, base_kernel, output, rows,
                                                    hidden_size, group_size, phase, nullptr,
                                                    stream);
}

hipError_t launch_dflash2_grouped_dynamic_conv_rows(
    const bf16_t* input,
    const bf16_t* dynamic,
    const bf16_t* base_kernel,
    bf16_t* output,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t group_size,
    uint32_t phase,
    const uint32_t* row_has_prev,
    hipStream_t stream) {
    if (input == nullptr || dynamic == nullptr || base_kernel == nullptr ||
        output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (phase >= kDFlash2ConvKernelSize) {
        return hipErrorInvalidValue;
    }
    if (hidden_size == 0u || group_size == 0u || hidden_size % group_size != 0u) {
        return hipErrorInvalidValue;
    }
    if (rows == 0u) {
        return hipSuccess;
    }
    const uint32_t groups = hidden_size / group_size;
    if ((hidden_size % 4u) == 0u && (group_size % 4u) == 0u &&
        ptr_aligned8(input) && ptr_aligned8(base_kernel) && ptr_aligned8(output)) {
        const uint32_t hidden4 = hidden_size >> 2u;
        const uint32_t group_size4 = group_size >> 2u;
        const uint32_t group_shift4 = exact_pow2_shift(group_size4);
        const dim3 grid((hidden4 + kDynamicConvThreads - 1u) / kDynamicConvThreads, rows, 1u);
        grouped_dynamic_conv_vec4_kernel<<<grid, kDynamicConvThreads, 0, stream>>>(
            reinterpret_cast<const bf16*>(input),
            reinterpret_cast<const bf16*>(dynamic),
            reinterpret_cast<const bf16*>(base_kernel),
            reinterpret_cast<bf16*>(output),
            row_has_prev,
            rows,
            hidden4,
            groups,
            group_size4,
            group_shift4,
            phase);
        return hipGetLastError();
    }
    const uint32_t total = rows * hidden_size;
    const uint32_t blocks = (total + kDynamicConvThreads - 1u) / kDynamicConvThreads;
    grouped_dynamic_conv_kernel<<<blocks, kDynamicConvThreads, 0, stream>>>(
        reinterpret_cast<const bf16*>(input),
        reinterpret_cast<const bf16*>(dynamic),
        reinterpret_cast<const bf16*>(base_kernel),
        reinterpret_cast<bf16*>(output),
        row_has_prev,
        rows,
        hidden_size,
        groups,
        group_size,
        phase);
    return hipGetLastError();
}

hipError_t launch_dflash2_conv_finish_residual_rmsnorm_bf16(
    const bf16_t* input,
    const bf16_t* dynamic,
    const bf16_t* base_kernel,
    const bf16_t* residual_in,
    bf16_t* residual_out,
    const bf16_t* norm_weight,
    bf16_t* norm_out,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t group_size,
    float eps,
    const uint32_t* row_has_prev,
    hipStream_t stream) {
    if (!input || !dynamic || !base_kernel || !residual_in || !residual_out ||
        (norm_weight == nullptr) != (norm_out == nullptr)) {
        return hipErrorInvalidValue;
    }
    if (hidden_size == 0u || group_size == 0u || hidden_size % group_size != 0u) {
        return hipErrorInvalidValue;
    }
    if (rows == 0u) return hipSuccess;
    const uint32_t groups = hidden_size / group_size;
    if ((hidden_size % 4u) == 0u && (group_size % 4u) == 0u &&
        ptr_aligned8(input) && ptr_aligned8(base_kernel) &&
        ptr_aligned8(residual_in) && ptr_aligned8(residual_out) &&
        (norm_weight == nullptr || (ptr_aligned8(norm_weight) && ptr_aligned8(norm_out)))) {
        const uint32_t hidden4 = hidden_size >> 2u;
        const uint32_t group_size4 = group_size >> 2u;
        const uint32_t group_shift4 = exact_pow2_shift(group_size4);
        conv_finish_residual_rmsnorm_vec4_kernel<<<rows, kDynamicConvFinishThreads, 0, stream>>>(
            reinterpret_cast<const bf16*>(input),
            reinterpret_cast<const bf16*>(dynamic),
            reinterpret_cast<const bf16*>(base_kernel),
            reinterpret_cast<const bf16*>(residual_in),
            reinterpret_cast<bf16*>(residual_out),
            reinterpret_cast<const bf16*>(norm_weight),
            reinterpret_cast<bf16*>(norm_out),
            row_has_prev,
            rows,
            hidden4,
            groups,
            group_size4,
            group_shift4,
            eps);
        return hipGetLastError();
    }
    conv_finish_residual_rmsnorm_kernel<<<rows, kDynamicConvThreads, 0, stream>>>(
        reinterpret_cast<const bf16*>(input),
        reinterpret_cast<const bf16*>(dynamic),
        reinterpret_cast<const bf16*>(base_kernel),
        reinterpret_cast<const bf16*>(residual_in),
        reinterpret_cast<bf16*>(residual_out),
        reinterpret_cast<const bf16*>(norm_weight),
        reinterpret_cast<bf16*>(norm_out),
        row_has_prev,
        rows,
        hidden_size,
        groups,
        group_size,
        eps);
    return hipGetLastError();
}

}
