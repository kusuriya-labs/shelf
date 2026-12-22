#include <shelf/kernels/optimized/linear/mxfp8.h>
#include <shelf/components/gpu_mcu/infrastructure/launch_recorder.h>

#include <shelf/core/memory/types.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <shelf/quantization/codec/e4m3_detail.h>
#include <shelf/quantization/mxfp8/mxfp8.h>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {
#if defined(SHELF_GPU_MCU_HSACO)
namespace m5_mxfp8_hsaco {
#endif
#if !defined(SHELF_GPU_MCU_HSACO)
namespace {
#endif

using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using float8_t = float __attribute__((ext_vector_type(8)));

constexpr uint32_t kTileOut = 16u;
[[maybe_unused]] constexpr uint32_t kTileRow = 16u;
constexpr uint32_t kBlockBytes = ::shelf::quantization::mxfp8::kMxfp8NativeBlockBytes;
constexpr uint32_t kGemvWarps = 8u;
constexpr uint32_t kGemvThreads = 32u * kGemvWarps;

#define MXFP8_ZERO8 {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}

__device__ __forceinline__ float mxfp8_bf16_to_f32(bf16_t v) {
    return __uint_as_float(static_cast<uint32_t>(v.data) << 16u);
}

__device__ __forceinline__ bf16_t mxfp8_f32_to_bf16(float x) {
    return bf16_t{__bfloat16_as_ushort(__float2bfloat16(x))};
}

__device__ __forceinline__ float mxfp8_e8m0_inv_to_f32(uint8_t byte) {
    const int32_t inv_exp = 254 - static_cast<int32_t>(byte);
    if (inv_exp <= 0) return __uint_as_float(0x00400000u);
    if (inv_exp >= 255) return __uint_as_float(0x7f000000u);
    return __uint_as_float(static_cast<uint32_t>(inv_exp) << 23u);
}

__device__ __forceinline__ float mxfp8_accumulate(float dot, uint8_t a, uint8_t b, float acc) {
    if (a == 255u || b == 255u) return __uint_as_float(0x7fc00000u);
    const int32_t exp_sum = static_cast<int32_t>(a) + static_cast<int32_t>(b) - 127;
    if (exp_sum <= 0 || exp_sum >= 255) return acc + ldexpf(dot, exp_sum - 127);
    return __builtin_fmaf(dot, __uint_as_float(static_cast<uint32_t>(exp_sum) << 23u), acc);
}

__device__ __forceinline__ uint8_t mxfp8_e8m0_from_amax(float amax) {
    if (!(amax > 0.0f)) return 0u;
    const float raw = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(raw);
    if (bits <= 0x00400000u) return 0u;
    const uint32_t rounded = (bits + 0x7fffffu) & 0x7f800000u;
    const uint32_t exp_u = rounded >> 23u;
    return static_cast<uint8_t>(exp_u >= 255u ? 254u : exp_u);
}

__device__ __forceinline__ float mxfp8_wave32_max(float x) {
    x = fmaxf(x, __shfl_xor(x, 16, 32));
    x = fmaxf(x, __shfl_xor(x, 8, 32));
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    return x;
}

__global__ void __launch_bounds__(256) quantize_bf16_to_mxfp8_act_frag_kernel(
    const bf16_t* __restrict__ input,
    uint8_t* __restrict__ act_codes,
    uint8_t* __restrict__ act_scales,
    uint32_t rows,
    uint32_t k,
    uint32_t k_padded,
    uint32_t input_row_stride) {
    const uint32_t nb = k_padded >> 5u;
    const uint32_t row_tiles = (rows + 15u) >> 4u;
    const uint32_t total_blocks = row_tiles * 16u * nb;
    const uint32_t wave_global = (blockIdx.x * 8u) + (threadIdx.x >> 5u);
    if (wave_global >= total_blocks) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ib = wave_global % nb;
    const uint32_t row = wave_global / nb;
    const uint32_t r_tile = row >> 4u;
    const uint32_t r_local = row & 15u;

    uint8_t q = 0u;
    uint8_t sbyte = 0u;
    if (row < rows) {
        const uint32_t col = (ib << 5u) + lane;
        const float x = (col < k)
            ? mxfp8_bf16_to_f32(input[static_cast<size_t>(row) * input_row_stride + col])
            : 0.0f;
        const float amax = mxfp8_wave32_max(fabsf(x));
        sbyte = mxfp8_e8m0_from_amax(amax);
        const float inv = (amax > 0.0f) ? mxfp8_e8m0_inv_to_f32(sbyte) : 0.0f;
        q = ::shelf::quantization::codec::device::e4m3_encode_u8(x * inv);
        if (lane == 0u) {
            act_scales[static_cast<size_t>(row) * nb + ib] = sbyte;
        }
    }

    const uint32_t b0 = static_cast<uint32_t>(q);
    const uint32_t b1 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(b0), 1, 32));
    const uint32_t b2 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(b0), 2, 32));
    const uint32_t b3 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(b0), 3, 32));
    if ((lane & 3u) == 0u) {
        const uint32_t packed = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        uint8_t* blk = act_codes +
            (static_cast<size_t>(r_tile) * nb + ib) * kBlockBytes;
        const uint32_t off = ::shelf::quantization::mxfp8::mxfp8_native_offset(r_local, lane);
        *reinterpret_cast<uint32_t*>(blk + off) = packed;
    }
}

template <uint32_t kRows, bool kExact, bool kFold>
__global__ void __launch_bounds__(kGemvThreads) gemv_mxfp8_bf16_kernel(
    const uint8_t* __restrict__ weight_codes,
    const uint8_t* __restrict__ weight_scales,
    const uint8_t* __restrict__ weight_ref,
    const bf16_t* __restrict__ input,
    void* __restrict__ output,
    uint32_t output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k,
    uint32_t k_padded,
    uint32_t weight_scale_stride,
    uint32_t input_row_stride,
    uint32_t output_row_stride) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m_lane = lane & 15u;
    const uint32_t k_group = lane >> 4u;

    const uint32_t out_tile = blockIdx.x;
    const uint32_t out_start = out_tile * kTileOut;
    if (out_start >= out_features) return;

    const uint32_t nb = k_padded >> 5u;
    const uint32_t o_self = out_start + m_lane;
    const bool out_valid = (o_self < out_features);

    const uint8_t* wrow = weight_codes +
        static_cast<size_t>(out_tile) * (static_cast<size_t>(nb) * kBlockBytes) +
        static_cast<size_t>(lane) * 16u;
    const uint8_t* wsrow = out_valid ? weight_scales + static_cast<size_t>(o_self) * weight_scale_stride : nullptr;

    const uint8_t ref = kFold && out_valid ? weight_ref[o_self] : 0u;

    float acc[kRows];
    #pragma unroll
    for (uint32_t t = 0u; t < kRows; ++t) acc[t] = 0.0f;

    const uint32_t ib_start = (nb * warp) / kGemvWarps;
    const uint32_t ib_stop = (nb * (warp + 1u)) / kGemvWarps;
    const int base_k = static_cast<int>(k_group * 8u);

    for (uint32_t ib = ib_start; ib < ib_stop; ++ib) {
        uint4 w = make_uint4(0u, 0u, 0u, 0u);
        uint8_t ws_byte = 0u;
        if (out_valid) {
            w = *reinterpret_cast<const uint4*>(wrow + static_cast<size_t>(ib) * kBlockBytes);
            if constexpr (!kFold) {
                ws_byte = wsrow[ib];
            }
        }

        const uint32_t col = (ib << 5u) + lane;
        #pragma unroll
        for (uint32_t t = 0u; t < kRows; ++t) {
            if (!kExact && t >= rows) continue;
            const float x = (col < k)
                ? mxfp8_bf16_to_f32(input[static_cast<size_t>(t) * input_row_stride + col])
                : 0.0f;
            const float amax = mxfp8_wave32_max(fabsf(x));
            const uint8_t as_byte = mxfp8_e8m0_from_amax(amax);
            const float inv = (amax > 0.0f) ? mxfp8_e8m0_inv_to_f32(as_byte) : 0.0f;
            const uint32_t q = static_cast<uint32_t>(
                ::shelf::quantization::codec::device::e4m3_encode_u8(x * inv));

            const uint32_t q1 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(q), 1, 32));
            const uint32_t q2 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(q), 2, 32));
            const uint32_t q3 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(q), 3, 32));
            const uint32_t word4 = q | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);

            const uint32_t a0 = static_cast<uint32_t>(__shfl(static_cast<int>(word4), base_k, 32));
            const uint32_t a1 = static_cast<uint32_t>(__shfl(static_cast<int>(word4), base_k + 4, 32));
            const uint32_t a2 = static_cast<uint32_t>(__shfl(static_cast<int>(word4), 16 + base_k, 32));
            const uint32_t a3 = static_cast<uint32_t>(__shfl(static_cast<int>(word4), 16 + base_k + 4, 32));

            float p = 0.0f;
            p = __builtin_amdgcn_dot4_f32_fp8_fp8(w.x, a0, p);
            p = __builtin_amdgcn_dot4_f32_fp8_fp8(w.y, a1, p);
            p = __builtin_amdgcn_dot4_f32_fp8_fp8(w.z, a2, p);
            p = __builtin_amdgcn_dot4_f32_fp8_fp8(w.w, a3, p);

            if (amax > 0.0f) {
                acc[t] = mxfp8_accumulate(p, kFold ? ref : ws_byte, as_byte, acc[t]);
            }
        }
    }

    __shared__ float red[kGemvWarps][kRows][kTileOut];
    #pragma unroll
    for (uint32_t t = 0u; t < kRows; ++t) {
        const float combined = acc[t] + __shfl_xor(acc[t], 16, 32);
        if (k_group == 0u) {
            red[warp][t][m_lane] = combined;
        }
    }
    detail::lds_barrier();

    if (warp == 0u && k_group == 0u && out_valid) {
        #pragma unroll
        for (uint32_t t = 0u; t < kRows; ++t) {
            if (!kExact && t >= rows) continue;
            float s = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < kGemvWarps; ++w) {
                s += red[w][t][m_lane];
            }
            const size_t out_idx = static_cast<size_t>(t) * output_row_stride + o_self;
            if (output_dtype == static_cast<uint32_t>(Mxfp8GemmOutputDType::BF16)) {
                static_cast<bf16_t*>(output)[out_idx] = mxfp8_f32_to_bf16(s);
            } else {
                static_cast<float*>(output)[out_idx] = s;
            }
        }
    }
}

template <int MB, bool kFold>
__global__ void __launch_bounds__(32) gemm_mxfp8_w8a8_wmma_kernel(
    const uint8_t* __restrict__ weight_codes,
    const uint8_t* __restrict__ weight_scales,
    const uint8_t* __restrict__ weight_ref,
    const uint8_t* __restrict__ act_codes,
    const uint8_t* __restrict__ act_scales,
    void* __restrict__ output,
    uint32_t output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride,
    uint32_t output_row_stride) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t tid = threadIdx.x;
    const uint32_t m_lane = tid & 15u;
    const uint32_t k_group = tid >> 4u;

    const uint32_t out_tile = blockIdx.x;
    const uint32_t out_start = out_tile * kTileOut;
    const uint32_t row_start = blockIdx.y * (static_cast<uint32_t>(MB) * kTileRow);
    if (out_start >= out_features || row_start >= rows) return;

    const uint32_t nb = k_padded >> 5u;
    const uint32_t o_self = out_start + m_lane;
    const bool out_valid = (o_self < out_features);

    const uint8_t* wrow = weight_codes +
        static_cast<size_t>(out_tile) * (static_cast<size_t>(nb) * kBlockBytes) +
        static_cast<size_t>(tid) * 16u;
    const uint8_t* wsrow = out_valid ? weight_scales + static_cast<size_t>(o_self) * weight_scale_stride : nullptr;

    const uint8_t* arow[MB];
    #pragma unroll
    for (int t = 0; t < MB; ++t) {
        arow[t] = row_start + static_cast<uint32_t>(t) * kTileRow < rows ? act_codes +
            (static_cast<size_t>(row_start >> 4u) + static_cast<size_t>(t)) *
                (static_cast<size_t>(nb) * kBlockBytes) +
            static_cast<size_t>(tid) * 16u : nullptr;
    }

    const uint8_t ref = kFold && out_valid ? weight_ref[o_self] : 0u;

    float8_t acc[MB];
    #pragma unroll
    for (int t = 0; t < MB; ++t) {
        acc[t] = float8_t MXFP8_ZERO8;
    }

    __shared__ uint8_t s_as[MB][16];

    for (uint32_t ib = 0u; ib < nb; ++ib) {
        int32x2_t w0 = {0, 0};
        int32x2_t w1 = {0, 0};
        uint8_t ws_byte = 0u;
        if (out_valid) {
            const uint4 wv = *reinterpret_cast<const uint4*>(
                wrow + static_cast<size_t>(ib) * kBlockBytes);
            w0 = int32x2_t{static_cast<int32_t>(wv.x), static_cast<int32_t>(wv.y)};
            w1 = int32x2_t{static_cast<int32_t>(wv.z), static_cast<int32_t>(wv.w)};
            if constexpr (!kFold) {
                ws_byte = wsrow[ib];
            }
        }

        #pragma unroll
        for (int t = 0; t < MB; ++t) {
            if (tid < 16u) {
                const uint32_t rr = row_start + static_cast<uint32_t>(t) * kTileRow + tid;
                s_as[t][tid] = (rr < rows)
                    ? act_scales[static_cast<size_t>(rr) * nb + ib]
                    : 0u;
            }
        }
        detail::lds_barrier();

        #pragma unroll
        for (int t = 0; t < MB; ++t) {
            int32x2_t a0 = {0, 0};
            int32x2_t a1 = {0, 0};
            if (row_start + static_cast<uint32_t>(t) * kTileRow + m_lane < rows) {
                const uint4 av = *reinterpret_cast<const uint4*>(
                    arow[t] + static_cast<size_t>(ib) * kBlockBytes);
                a0 = int32x2_t{static_cast<int32_t>(av.x), static_cast<int32_t>(av.y)};
                a1 = int32x2_t{static_cast<int32_t>(av.z), static_cast<int32_t>(av.w)};
            }
            float8_t c = float8_t MXFP8_ZERO8;
            c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, w0, c);
            c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, w1, c);
            const uint32_t s_base = 8u * k_group;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t as_b = s_as[t][s_base + static_cast<uint32_t>(j)];
                acc[t][j] = mxfp8_accumulate(c[j], kFold ? ref : ws_byte, as_b, acc[t][j]);
            }
        }
    }

    if (!out_valid) return;
    #pragma unroll
    for (int t = 0; t < MB; ++t) {
        const uint32_t r_base = row_start + static_cast<uint32_t>(t) * kTileRow + 8u * k_group;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t r = r_base + static_cast<uint32_t>(j);
            if (r >= rows) continue;
            const float v = acc[t][j];
            const size_t out_idx = static_cast<size_t>(r) * output_row_stride + o_self;
            if (output_dtype == static_cast<uint32_t>(Mxfp8GemmOutputDType::BF16)) {
                static_cast<bf16_t*>(output)[out_idx] = mxfp8_f32_to_bf16(v);
            } else {
                static_cast<float*>(output)[out_idx] = v;
            }
        }
    }
#else
    (void)weight_codes; (void)weight_scales; (void)weight_ref;
    (void)act_codes; (void)act_scales; (void)output; (void)output_dtype;
    (void)rows; (void)out_features; (void)k_padded;
    (void)weight_scale_stride; (void)output_row_stride;
#endif
}

#if !defined(SHELF_GPU_MCU_HSACO)
}
#endif

hipError_t launch_mxfp8_quantize_activations_bf16(
    const bf16_t* input,
    uint8_t* act_codes,
    uint8_t* act_scales,
    uint32_t rows,
    uint32_t k,
    uint32_t k_padded,
    uint32_t input_row_stride,
    hipStream_t stream) {
    if (rows == 0u || k_padded == 0u) return hipSuccess;
    if ((k_padded % 32u) != 0u || k > k_padded || input_row_stride < k || input == nullptr || act_codes == nullptr || act_scales == nullptr) {
        return hipErrorInvalidValue;
    }
    const uint32_t nb = k_padded >> 5u;
    if (rows > UINT32_MAX - 15u || (static_cast<uint64_t>(rows) + 15u) / 16u * 16u * nb > UINT32_MAX - 7u) {
        return hipErrorInvalidValue;
    }
    const uint32_t row_tiles = (rows + 15u) >> 4u;
    const uint32_t total_waves = row_tiles * 16u * nb;
    const uint32_t blocks = (total_waves + 7u) >> 3u;
    SHELF_M5_LAUNCH(
        quantize_bf16_to_mxfp8_act_frag_kernel,
        dim3(blocks), dim3(256u), 0u, stream,
        input, act_codes, act_scales, rows, k, k_padded, input_row_stride);
    return hipGetLastError();
}

hipError_t launch_gemv_mxfp8_bf16(
    const uint8_t* weight_codes,
    const uint8_t* weight_scales,
    const uint8_t* weight_ref,
    const bf16_t* input,
    void* output,
    Mxfp8GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t input_row_stride,
    uint32_t output_row_stride,
    hipStream_t stream) {
    if (rows == 0u || out_features == 0u || k_padded == 0u) return hipSuccess;
    if (k > k_padded || input_row_stride < k || output_row_stride < out_features ||
        weight_scale_stride_bytes < k_padded / 32u || out_features > UINT32_MAX - 15u ||
        (k_padded % 32u) != 0u || rows > 4u || weight_codes == nullptr || weight_scales == nullptr ||
        input == nullptr || output == nullptr) {
        return hipErrorInvalidValue;
    }
    const dim3 grid((out_features + kTileOut - 1u) / kTileOut, 1u, 1u);
    const uint32_t dtype_u = static_cast<uint32_t>(output_dtype);
    const bool fold = (weight_ref != nullptr);

    auto launch = [&]<uint32_t kRows, bool kExact, bool kFold>() -> hipError_t {
        SHELF_M5_LAUNCH(
            (gemv_mxfp8_bf16_kernel<kRows, kExact, kFold>),
            grid, dim3(kGemvThreads), 0u, stream,
            weight_codes, weight_scales, weight_ref, input, output, dtype_u,
            rows, out_features, k, k_padded, weight_scale_stride_bytes,
            input_row_stride, output_row_stride);
        return hipGetLastError();
    };

    if (rows == 1u) {
        return fold ? launch.template operator()<1u, true, true>()
                    : launch.template operator()<1u, true, false>();
    }
    if (rows == 2u) {
        return fold ? launch.template operator()<2u, true, true>()
                    : launch.template operator()<2u, true, false>();
    }
    if (rows == 4u) {
        return fold ? launch.template operator()<4u, true, true>()
                    : launch.template operator()<4u, true, false>();
    }
    return fold ? launch.template operator()<4u, false, true>()
                : launch.template operator()<4u, false, false>();
}

hipError_t launch_gemm_mxfp8_w8a8_wmma(
    const uint8_t* weight_codes,
    const uint8_t* weight_scales,
    const uint8_t* weight_ref,
    const uint8_t* act_codes,
    const uint8_t* act_scales,
    void* output,
    Mxfp8GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream) {
    if (rows == 0u || out_features == 0u || k_padded == 0u) return hipSuccess;
    if (output_row_stride < out_features || weight_scale_stride_bytes < k_padded / 32u ||
        out_features > UINT32_MAX - 15u || rows > UINT32_MAX - 31u ||
        (k_padded % 32u) != 0u || weight_codes == nullptr || weight_scales == nullptr ||
        act_codes == nullptr || act_scales == nullptr || output == nullptr) {
        return hipErrorInvalidValue;
    }
    const uint32_t dtype_u = static_cast<uint32_t>(output_dtype);
    const bool fold = (weight_ref != nullptr);
    const uint32_t n_tiles = (out_features + kTileOut - 1u) / kTileOut;
    if (rows >= 32u) {
        const uint32_t m_tiles = (rows + 31u) / 32u;
        const dim3 grid(n_tiles, m_tiles, 1u);
        if (fold) {
            SHELF_M5_LAUNCH(
                (gemm_mxfp8_w8a8_wmma_kernel<2, true>),
                grid, dim3(32u), 0u, stream,
                weight_codes, weight_scales, weight_ref, act_codes, act_scales, output,
                dtype_u, rows, out_features, k_padded, weight_scale_stride_bytes, output_row_stride);
        } else {
            SHELF_M5_LAUNCH(
                (gemm_mxfp8_w8a8_wmma_kernel<2, false>),
                grid, dim3(32u), 0u, stream,
                weight_codes, weight_scales, weight_ref, act_codes, act_scales, output,
                dtype_u, rows, out_features, k_padded, weight_scale_stride_bytes, output_row_stride);
        }
        return hipGetLastError();
    }
    const uint32_t m_tiles = (rows + 15u) / 16u;
    const dim3 grid(n_tiles, m_tiles, 1u);
    if (fold) {
        SHELF_M5_LAUNCH(
            (gemm_mxfp8_w8a8_wmma_kernel<1, true>),
            grid, dim3(32u), 0u, stream,
            weight_codes, weight_scales, weight_ref, act_codes, act_scales, output,
            dtype_u, rows, out_features, k_padded, weight_scale_stride_bytes, output_row_stride);
    } else {
        SHELF_M5_LAUNCH(
            (gemm_mxfp8_w8a8_wmma_kernel<1, false>),
            grid, dim3(32u), 0u, stream,
            weight_codes, weight_scales, weight_ref, act_codes, act_scales, output,
            dtype_u, rows, out_features, k_padded, weight_scale_stride_bytes, output_row_stride);
    }
    return hipGetLastError();
}

#if !defined(SHELF_GPU_MCU_HSACO)
hipError_t launch_linear_mxfp8_bf16(
    const uint8_t* weight_codes,
    const uint8_t* weight_scales,
    const uint8_t* weight_ref,
    const bf16_t* input,
    uint8_t* scratch_act_codes,
    uint8_t* scratch_act_scales,
    void* output,
    Mxfp8GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t input_row_stride,
    uint32_t output_row_stride,
    hipStream_t stream) {
    if (rows == 0u || out_features == 0u || k_padded == 0u) return hipSuccess;
    if (rows <= 4u) {
        return launch_gemv_mxfp8_bf16(
            weight_codes, weight_scales, weight_ref, input, output, output_dtype,
            rows, out_features, k, k_padded, weight_scale_stride_bytes,
            input_row_stride, output_row_stride, stream);
    }
    hipError_t err = launch_mxfp8_quantize_activations_bf16(
        input, scratch_act_codes, scratch_act_scales,
        rows, k, k_padded, input_row_stride, stream);
    if (err != hipSuccess) return err;
    return launch_gemm_mxfp8_w8a8_wmma(
        weight_codes, weight_scales, weight_ref,
        scratch_act_codes, scratch_act_scales,
        output, output_dtype, rows, out_features, k_padded,
        weight_scale_stride_bytes, output_row_stride, stream);
}
#endif

#if defined(SHELF_GPU_MCU_HSACO)
}
#endif
}  // namespace shelf::kernel
