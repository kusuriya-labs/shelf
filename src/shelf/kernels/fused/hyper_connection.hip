#include <shelf/kernels/fused/hyper_connection.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>

#include <shelf/core/memory/types.h>
#include <shelf/kernels/optimized/detail/device_arch.h>
#include <shelf/kernels/optimized/detail/rmsnorm_device.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h>
#endif

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace shelf::kernel {
namespace {

constexpr uint32_t kBlock = 256u;

__device__ __forceinline__ float bf16_load(const shelf::bf16_t* p) {
    return __uint_as_float(static_cast<std::uint32_t>(p->data) << 16);
}

__device__ __forceinline__ shelf::bf16_t bf16_store(float value) {
    return shelf::bf16_t{static_cast<std::uint16_t>(__bfloat16_as_ushort(
        __float2bfloat16(value)))};
}

__device__ __forceinline__ float hc_bits_load(uint32_t bits) {
    return __uint_as_float(bits << 16u);
}

__device__ __forceinline__ uint32_t hc_bits_store(float value) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(value)));
}

__global__ __launch_bounds__(kBlock) void hyper_mix_kernel(HyperMixArgs args) {
    const uint32_t row = blockIdx.x;
    const shelf::bf16_t* gate = static_cast<const shelf::bf16_t*>(args.gate) +
                                static_cast<std::uint64_t>(row) * args.gate_stride;
    const shelf::bf16_t* normed = static_cast<const shelf::bf16_t*>(args.normed) +
                                  static_cast<std::uint64_t>(row) * args.normed_stride;
    shelf::bf16_t* output = static_cast<shelf::bf16_t*>(args.output) +
                            static_cast<std::uint64_t>(row) * args.output_stride;
    for (uint32_t i = threadIdx.x; i < args.hidden; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t h = 0; h < args.hc; ++h) {
            const std::uint32_t offset = h * args.hidden + i;
            float g = bf16_load(gate + offset);
            if (args.sigmoid_gate != 0u) g = 1.0f / (1.0f + __expf(-g));
            acc += g * bf16_load(normed + offset);
        }
        output[i] = bf16_store(acc / static_cast<float>(args.hc));
    }
}

__global__ __launch_bounds__(kBlock) void hyper_mix_vec8_kernel(HyperMixArgs args) {
    const uint32_t row = blockIdx.x;
    const shelf::bf16_t* gate = static_cast<const shelf::bf16_t*>(args.gate) +
                                static_cast<std::uint64_t>(row) * args.gate_stride;
    const shelf::bf16_t* normed = static_cast<const shelf::bf16_t*>(args.normed) +
                                  static_cast<std::uint64_t>(row) * args.normed_stride;
    shelf::bf16_t* output = static_cast<shelf::bf16_t*>(args.output) +
                            static_cast<std::uint64_t>(row) * args.output_stride;
    const uint32_t chunks = args.hidden >> 3u;
    for (uint32_t chunk = threadIdx.x; chunk < chunks; chunk += blockDim.x) {
        const uint32_t base = chunk << 3u;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t h = 0u; h < args.hc; ++h) {
            const uint32_t offset = h * args.hidden + base;
            const uint4 gv = *reinterpret_cast<const uint4*>(gate + offset);
            const uint4 nv = *reinterpret_cast<const uint4*>(normed + offset);
            const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
            const uint32_t nw[4] = {nv.x, nv.y, nv.z, nv.w};
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                float g0 = hc_bits_load(gw[p] & 0xFFFFu);
                float g1 = hc_bits_load(gw[p] >> 16u);
                if (args.sigmoid_gate != 0u) {
                    g0 = 1.0f / (1.0f + __expf(-g0));
                    g1 = 1.0f / (1.0f + __expf(-g1));
                }
                acc[2u * p + 0u] = __fmaf_rn(g0, hc_bits_load(nw[p] & 0xFFFFu), acc[2u * p + 0u]);
                acc[2u * p + 1u] = __fmaf_rn(g1, hc_bits_load(nw[p] >> 16u), acc[2u * p + 1u]);
            }
        }
        uint32_t ow[4];
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            ow[p] = hc_bits_store(acc[2u * p + 0u] / static_cast<float>(args.hc)) |
                    (hc_bits_store(acc[2u * p + 1u] / static_cast<float>(args.hc)) << 16u);
        }
        *reinterpret_cast<uint4*>(output + base) = uint4{ow[0], ow[1], ow[2], ow[3]};
    }
}

constexpr uint32_t kUpMixWarps = 8u;
constexpr uint32_t kUpMixThreads = kUpMixWarps * 32u;
constexpr uint32_t kUpMixMaxHc = kHyperUpMixMaxHc;

__device__ __forceinline__ float bf16_round_f32(float value) {
    return __uint_as_float(static_cast<std::uint32_t>(
                               __bfloat16_as_ushort(__float2bfloat16(value)))
                           << 16);
}

template <bool kInt8W32>
__device__ __forceinline__ float load_up_mix_weight(
    const HyperUpMixArgs& args, uint32_t row_idx, uint32_t kk, uint32_t lane) {
    if constexpr (kInt8W32) {
        const auto* codes = static_cast<const int8_t*>(args.up_weight);
        const auto* scales = static_cast<const __half*>(args.up_scales);
        const std::uint64_t code_idx = static_cast<std::uint64_t>(row_idx) * args.k + kk;
        const std::uint64_t scale_idx =
            static_cast<std::uint64_t>(row_idx) * (args.k >> 5u) + (kk >> 5u);
        const float group_scale = __shfl(
            (lane == 0u) ? __half2float(scales[scale_idx]) : 0.0f, 0, 32);
        return static_cast<float>(codes[code_idx]) * group_scale;
    } else {
        (void)lane;
        const shelf::bf16_t* up = static_cast<const shelf::bf16_t*>(args.up_weight);
        return bf16_load(up + static_cast<std::uint64_t>(row_idx) * args.k + kk);
    }
}

template <bool kInt8W32>
__global__ __launch_bounds__(kUpMixThreads) void hyper_up_mix_kernel(HyperUpMixArgs args) {
    const uint32_t row = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i = blockIdx.x * kUpMixWarps + warp;
    if (row >= args.rows || i >= args.hidden) return;
    const shelf::bf16_t* input = static_cast<const shelf::bf16_t*>(args.input) +
                                 static_cast<std::uint64_t>(row) * args.input_stride;
    float gate_sum[kUpMixMaxHc];
    #pragma unroll
    for (uint32_t h = 0u; h < kUpMixMaxHc; ++h) gate_sum[h] = 0.0f;
    for (uint32_t kk = lane; kk < args.k; kk += 32u) {
        const float x = bf16_load(input + kk);
        #pragma unroll
        for (uint32_t h = 0u; h < kUpMixMaxHc; ++h) {
            if (h < args.hc)
                gate_sum[h] += load_up_mix_weight<kInt8W32>(args, h * args.hidden + i, kk, lane) * x;
        }
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        #pragma unroll
        for (uint32_t h = 0u; h < kUpMixMaxHc; ++h)
            gate_sum[h] += __shfl_down(gate_sum[h], off, 32);
    }
    if (lane != 0u) return;
    const shelf::bf16_t* normed = static_cast<const shelf::bf16_t*>(args.normed) +
                                  static_cast<std::uint64_t>(row) * args.normed_stride;
    float total = 0.0f;
    #pragma unroll
    for (uint32_t h = 0u; h < kUpMixMaxHc; ++h) {
        if (h >= args.hc) break;
        const float g = bf16_round_f32(gate_sum[h]);
        const float gate = (args.sigmoid_gate != 0u) ? (1.0f / (1.0f + __expf(-g))) : g;
        total += gate * bf16_load(normed + h * args.hidden + i);
    }
    shelf::bf16_t* out = static_cast<shelf::bf16_t*>(args.output) +
                         static_cast<std::uint64_t>(row) * args.output_stride;
    out[i] = bf16_store(total / static_cast<float>(args.hc));
}

template <uint32_t kRowsTile, bool kInt8W32>
__global__ __launch_bounds__(kUpMixThreads) void hyper_up_mix_rows_kernel(
    HyperUpMixArgs args) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i = blockIdx.x * kUpMixWarps + warp;
    const uint32_t row0 = blockIdx.y * kRowsTile;
    if (i >= args.hidden || row0 >= args.rows) return;
    const uint32_t rows = min(kRowsTile, args.rows - row0);
    float gate_sum[kRowsTile][kUpMixMaxHc];
    #pragma unroll
    for (uint32_t r = 0u; r < kRowsTile; ++r)
        #pragma unroll
        for (uint32_t h = 0u; h < kUpMixMaxHc; ++h) gate_sum[r][h] = 0.0f;
    for (uint32_t kk = lane; kk < args.k; kk += 32u) {
        float w[kUpMixMaxHc];
        #pragma unroll
        for (uint32_t h = 0u; h < kUpMixMaxHc; ++h)
            w[h] = h < args.hc ? load_up_mix_weight<kInt8W32>(args, h * args.hidden + i, kk, lane) : 0.0f;
        #pragma unroll
        for (uint32_t r = 0u; r < kRowsTile; ++r) {
            if (r >= rows) break;
            const shelf::bf16_t* input = static_cast<const shelf::bf16_t*>(args.input) +
                static_cast<std::uint64_t>(row0 + r) * args.input_stride;
            const float x = bf16_load(input + kk);
            #pragma unroll
            for (uint32_t h = 0u; h < kUpMixMaxHc; ++h)
                if (h < args.hc) gate_sum[r][h] += w[h] * x;
        }
    }
    #pragma unroll
    for (uint32_t r = 0u; r < kRowsTile; ++r) {
        if (r >= rows) break;
        #pragma unroll
        for (uint32_t h = 0u; h < kUpMixMaxHc; ++h) {
            if (h >= args.hc) break;
            #pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u)
                gate_sum[r][h] += __shfl_down(gate_sum[r][h], off, 32);
        }
    }
    if (lane != 0u) return;
    #pragma unroll
    for (uint32_t r = 0u; r < kRowsTile; ++r) {
        if (r >= rows) break;
        const uint32_t row = row0 + r;
        const shelf::bf16_t* normed = static_cast<const shelf::bf16_t*>(args.normed) +
                                      static_cast<std::uint64_t>(row) * args.normed_stride;
        float total = 0.0f;
        #pragma unroll
        for (uint32_t h = 0u; h < kUpMixMaxHc; ++h) {
            if (h >= args.hc) break;
            const float g = bf16_round_f32(gate_sum[r][h]);
            const float gate = (args.sigmoid_gate != 0u) ? (1.0f / (1.0f + __expf(-g))) : g;
            total += gate * bf16_load(normed + h * args.hidden + i);
        }
        shelf::bf16_t* out = static_cast<shelf::bf16_t*>(args.output) +
                             static_cast<std::uint64_t>(row) * args.output_stride;
        out[i] = bf16_store(total / static_cast<float>(args.hc));
    }
}

__device__ __forceinline__ float hc_warp_sum(float v) {
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ uint32_t hc_i8x2_to_bf16x2(int32_t a, int32_t b) {
    const uint32_t fa = __float_as_uint(static_cast<float>(a)) >> 16u;
    const uint32_t fb = __float_as_uint(static_cast<float>(b)) & 0xFFFF0000u;
    return fa | fb;
}

__device__ __forceinline__ float hc_accumulate_bf16_pair(uint32_t a, uint32_t b, float acc) {
    acc = __fmaf_rn(__uint_as_float(a << 16u), __uint_as_float(b << 16u), acc);
    return __fmaf_rn(__uint_as_float(a & 0xFFFF0000u), __uint_as_float(b & 0xFFFF0000u), acc);
}

__device__ __forceinline__ void hc_unpack_i8x8_to_bf16x2(uint2 wv, uint32_t (&wb)[4]) {
    wb[0] = hc_i8x2_to_bf16x2(static_cast<int8_t>(wv.x & 0xFFu),
                              static_cast<int8_t>((wv.x >> 8u) & 0xFFu));
    wb[1] = hc_i8x2_to_bf16x2(static_cast<int8_t>((wv.x >> 16u) & 0xFFu),
                              static_cast<int8_t>((wv.x >> 24u) & 0xFFu));
    wb[2] = hc_i8x2_to_bf16x2(static_cast<int8_t>(wv.y & 0xFFu),
                              static_cast<int8_t>((wv.y >> 8u) & 0xFFu));
    wb[3] = hc_i8x2_to_bf16x2(static_cast<int8_t>((wv.y >> 16u) & 0xFFu),
                              static_cast<int8_t>((wv.y >> 24u) & 0xFFu));
}

__device__ __forceinline__ float hc_dot8_bf16x2(const uint32_t (&wb)[4], uint4 xv) {
    float dot = 0.0f;
    dot = hc_accumulate_bf16_pair(wb[0], xv.x, dot);
    dot = hc_accumulate_bf16_pair(wb[1], xv.y, dot);
    dot = hc_accumulate_bf16_pair(wb[2], xv.z, dot);
    dot = hc_accumulate_bf16_pair(wb[3], xv.w, dot);
    return dot;
}

__device__ __forceinline__ float hc_dot8_i8_bf16(uint2 wv, uint4 xv) {
    uint32_t wb[4];
    hc_unpack_i8x8_to_bf16x2(wv, wb);
    return hc_dot8_bf16x2(wb, xv);
}

template <uint32_t kRowsTile, bool kExact>
__global__ __launch_bounds__(kUpMixThreads) void hyper_up_mix_int8_w32_vec_kernel(
    HyperUpMixArgs args) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i = blockIdx.x * kUpMixWarps + warp;
    const uint32_t row0 = blockIdx.y * kRowsTile;
    if (i >= args.hidden || row0 >= args.rows) return;
    const uint32_t rows = kExact ? kRowsTile : min(kRowsTile, args.rows - row0);

    const uint8_t* up_codes = static_cast<const uint8_t*>(args.up_weight);
    const __half* up_scales = static_cast<const __half*>(args.up_scales);
    const shelf::bf16_t* input_base = static_cast<const shelf::bf16_t*>(args.input);
    const uint32_t k_groups = args.k >> 5u;
    const uint32_t lane4 = lane & 3u;
    const uint32_t grp_in_wave = lane >> 2u;

    float gate_sum[kRowsTile][4];
#pragma unroll
    for (uint32_t r = 0u; r < kRowsTile; ++r) {
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) gate_sum[r][h] = 0.0f;
    }

    for (uint32_t g = grp_in_wave; g < k_groups; g += 8u) {
        const uint32_t k_off = (g << 5u) + (lane4 << 3u);
        uint2 wv[4];
        float ws[4];
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            const uint64_t row_idx = static_cast<uint64_t>(h) * args.hidden + i;
            wv[h] = *reinterpret_cast<const uint2*>(up_codes + row_idx * args.k + k_off);
            ws[h] = __half2float(up_scales[row_idx * k_groups + g]);
        }
#pragma unroll
        for (uint32_t r = 0u; r < kRowsTile; ++r) {
            if (kExact || r < rows) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    input_base + static_cast<uint64_t>(row0 + r) * args.input_stride + k_off);
#pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) {
                    gate_sum[r][h] = __fmaf_rn(hc_dot8_i8_bf16(wv[h], xv), ws[h], gate_sum[r][h]);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0u; r < kRowsTile; ++r) {
        if (kExact || r < rows) {
#pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                gate_sum[r][h] = hc_warp_sum(gate_sum[r][h]);
            }
        }
    }

    if (lane != 0u) return;
#pragma unroll
    for (uint32_t r = 0u; r < kRowsTile; ++r) {
        if (kExact || r < rows) {
            const uint32_t row = row0 + r;
            const shelf::bf16_t* normed = static_cast<const shelf::bf16_t*>(args.normed) +
                                          static_cast<std::uint64_t>(row) * args.normed_stride;
            float total = 0.0f;
#pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                const float g = bf16_round_f32(gate_sum[r][h]);
                const float gate = (args.sigmoid_gate != 0u) ? (1.0f / (1.0f + __expf(-g))) : g;
                total = __fmaf_rn(gate, bf16_load(normed + h * args.hidden + i), total);
            }
            shelf::bf16_t* out = static_cast<shelf::bf16_t*>(args.output) +
                                 static_cast<std::uint64_t>(row) * args.output_stride;
            out[i] = bf16_store(total * 0.25f);
        }
    }
}

using short8_t = short __attribute__((ext_vector_type(8)));
using float8_t = float __attribute__((ext_vector_type(8)));
using i32x2_t = int32_t __attribute__((ext_vector_type(2)));
using i32x8_t = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int8_t hc_i8_code(float v) {
    const float rounded = rintf(v);
    const float clamped = fminf(fmaxf(rounded, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int32_t>(clamped));
}

__device__ __forceinline__ uint32_t hc_pack_i8x4(
    float v0, float v1, float v2, float v3, float inv) {
    return static_cast<uint32_t>(static_cast<uint8_t>(hc_i8_code(v0 * inv))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(hc_i8_code(v1 * inv))) << 8u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(hc_i8_code(v2 * inv))) << 16u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(hc_i8_code(v3 * inv))) << 24u);
}

template <uint32_t kHc, uint32_t kRowsTile>
__global__ __launch_bounds__((kRowsTile / 16u) * 32u, 2) void hyper_up_mix_wide_kernel(
    HyperUpMixArgs args) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr uint32_t kCh = 16u;
    constexpr uint32_t kNt = kHc * kCh;
    constexpr uint32_t kKt = 32u;
    constexpr uint32_t kPitch = 40u;
    constexpr uint32_t kWaves = kRowsTile / 16u;
    constexpr uint32_t kThreads = kWaves * 32u;
    constexpr uint32_t kKV = kKt / 8u;
    constexpr uint32_t kRS = kThreads / kKV;
    constexpr uint32_t kAV = kRowsTile / kRS;
    constexpr uint32_t kBV = kNt / kRS;
    constexpr uint32_t kNV = (kRowsTile * kHc * (kCh / 8u)) / kThreads;
    constexpr uint32_t kGemmShorts = (kRowsTile + kNt) * kPitch;
    constexpr uint32_t kNormShorts = kRowsTile * kHc * kCh;
    constexpr uint32_t kSmemShorts = kGemmShorts > kNormShorts ? kGemmShorts : kNormShorts;

    static_assert(kWaves * 16u == kRowsTile);
    static_assert(kRowsTile % kRS == 0u && kNt % kRS == 0u);
    static_assert((kRowsTile * kHc * (kCh / 8u)) % kThreads == 0u);

    alignas(16) __shared__ uint16_t smem[kSmemShorts];
    uint16_t* const sA = smem;
    uint16_t* const sB = smem + kRowsTile * kPitch;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t r0 = blockIdx.y * kRowsTile;
    const uint32_t i0 = blockIdx.x * kCh;
    if (r0 >= args.rows || i0 >= args.hidden) return;

    const shelf::bf16_t* input_base = static_cast<const shelf::bf16_t*>(args.input);
    const shelf::bf16_t* up_base = static_cast<const shelf::bf16_t*>(args.up_weight);
    const shelf::bf16_t* normed_base = static_cast<const shelf::bf16_t*>(args.normed);
    shelf::bf16_t* out_base = static_cast<shelf::bf16_t*>(args.output);

    const uint32_t k8a = (tid % kKV) * 8u;
    const uint32_t tr = tid / kKV;

    uint4 pa[kAV];
    uint4 pb[kBV];
    auto fetch = [&](uint64_t k0) {
        const uint64_t kk = k0 + k8a;
        const bool in = (kk + 8u <= args.k);
        #pragma unroll
        for (uint32_t i = 0u; i < kAV; ++i) {
            uint32_t r = r0 + tr + i * kRS;
            if (r >= args.rows) r = args.rows - 1u;
            pa[i] = in ? *reinterpret_cast<const uint4*>(
                             input_base + static_cast<uint64_t>(r) * args.input_stride + kk)
                       : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kBV; ++i) {
            const uint32_t tt = tr + i * kRS;
            const uint32_t c = tt >> 4u;
            const uint32_t ch = tt & 15u;
            const uint64_t j = static_cast<uint64_t>(c) * args.hidden + i0 + ch;
            pb[i] = in ? *reinterpret_cast<const uint4*>(up_base + j * args.k + kk)
                       : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    float8_t acc[kHc];
    #pragma unroll
    for (uint32_t c = 0u; c < kHc; ++c) {
        acc[c] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t lane_lo = lane & 15u;
    const uint32_t k_half = lane >> 4u;
    const uint32_t a_row = wave * 16u + lane_lo;

    fetch(0u);
    for (uint64_t k0 = 0u; k0 < args.k; k0 += kKt) {
        if (k0 > 0u) __syncthreads();
        #pragma unroll
        for (uint32_t i = 0u; i < kAV; ++i) {
            *reinterpret_cast<uint4*>(&sA[(tr + i * kRS) * kPitch + k8a]) = pa[i];
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kBV; ++i) {
            *reinterpret_cast<uint4*>(&sB[(tr + i * kRS) * kPitch + k8a]) = pb[i];
        }
        __syncthreads();
        if (k0 + kKt < args.k) fetch(k0 + kKt);
        #pragma unroll
        for (uint32_t ks = 0u; ks < kKt / 16u; ++ks) {
            const uint32_t k_off = ks * 16u + k_half * 8u;
            const short8_t af = __builtin_bit_cast(
                short8_t, *reinterpret_cast<const uint4*>(&sA[a_row * kPitch + k_off]));
            #pragma unroll
            for (uint32_t c = 0u; c < kHc; ++c) {
                const uint32_t b_row = c * 16u + lane_lo;
                const short8_t bf = __builtin_bit_cast(
                    short8_t, *reinterpret_cast<const uint4*>(&sB[b_row * kPitch + k_off]));
                acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, acc[c]);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t i = 0u; i < kNV; ++i) {
        const uint32_t idx = tid + i * kThreads;
        const uint32_t rl = idx / (kHc * 2u);
        const uint32_t rem = idx % (kHc * 2u);
        const uint32_t c = rem >> 1u;
        const uint32_t i8 = (rem & 1u) * 8u;
        const uint32_t r = r0 + rl;
        uint4 nv = make_uint4(0u, 0u, 0u, 0u);
        if (r < args.rows) {
            nv = *reinterpret_cast<const uint4*>(
                normed_base + static_cast<uint64_t>(r) * args.normed_stride +
                static_cast<uint64_t>(c) * args.hidden + i0 + i8);
        }
        *reinterpret_cast<uint4*>(&smem[(rl * kHc + c) * kCh + i8]) = nv;
    }
    __syncthreads();

    const float inv_hc = 1.0f / static_cast<float>(kHc);
    const uint32_t e0 = 8u * (lane >> 4u);
    const uint32_t nn = lane & 15u;
    uint16_t out_vals[8];
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t rl = wave * 16u + e0 + e;
        float total = 0.0f;
        #pragma unroll
        for (uint32_t c = 0u; c < kHc; ++c) {
            const float g = bf16_round_f32(acc[c][e]);
            const float gate = (args.sigmoid_gate != 0u) ? (1.0f / (1.0f + __expf(-g))) : g;
            const float nv = hc_bits_load(static_cast<uint32_t>(smem[(rl * kHc + c) * kCh + nn]));
            total = __fmaf_rn(gate, nv, total);
        }
        out_vals[e] = static_cast<uint16_t>(hc_bits_store(total * inv_hc));
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t rl = wave * 16u + e0 + e;
        smem[rl * kCh + nn] = out_vals[e];
    }
    __syncthreads();

    const uint32_t out_rl = tid >> 1u;
    const uint32_t out_i8 = (tid & 1u) * 8u;
    const uint32_t out_r = r0 + out_rl;
    if (out_r < args.rows) {
        *reinterpret_cast<uint4*>(
            out_base + static_cast<uint64_t>(out_r) * args.output_stride + i0 + out_i8) =
            *reinterpret_cast<const uint4*>(&smem[out_rl * kCh + out_i8]);
    }
#else
    (void)args;
#endif
}

template <uint32_t kHc, uint32_t kRowsTile>
__global__ __launch_bounds__((kRowsTile / 16u) * 32u, 2) void hyper_up_mix_wide_w8a8_kernel(
    HyperUpMixArgs args) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr uint32_t kCh = 16u;
    constexpr uint32_t kNt = kHc * kCh;
    constexpr uint32_t kKt = 32u;
    constexpr uint32_t kPitch = 40u;
    constexpr uint32_t kWaves = kRowsTile / 16u;
    constexpr uint32_t kThreads = kWaves * 32u;
    constexpr uint32_t kARS = kThreads >> 3u;
    constexpr uint32_t kAR = kRowsTile / kARS;
    constexpr uint32_t kNV = (kRowsTile * kHc * (kCh / 8u)) / kThreads;

    static_assert(kWaves * 16u == kRowsTile);
    static_assert(kRowsTile % kARS == 0u);
    static_assert((kRowsTile * kHc * (kCh / 8u)) % kThreads == 0u);
    static_assert(kThreads == 128u || kThreads == 256u);

    union alignas(16) SharedBuf {
        struct {
            uint8_t sA[kRowsTile * kPitch];
            uint8_t sB[kNt * kPitch];
            float sAS[kRowsTile];
            float sWS[kNt];
        } gemm;
        uint16_t norm[kRowsTile * kHc * kCh];
    };
    __shared__ SharedBuf smem;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t r0 = blockIdx.y * kRowsTile;
    const uint32_t i0 = blockIdx.x * kCh;
    if (r0 >= args.rows || i0 >= args.hidden) return;

    const shelf::bf16_t* input_base = static_cast<const shelf::bf16_t*>(args.input);
    const uint8_t* up_codes = static_cast<const uint8_t*>(args.up_weight);
    const uint16_t* up_scales = static_cast<const uint16_t*>(args.up_scales);
    const shelf::bf16_t* normed_base = static_cast<const shelf::bf16_t*>(args.normed);
    shelf::bf16_t* out_base = static_cast<shelf::bf16_t*>(args.output);

    const uint32_t lane_in_grp = tid & 7u;
    const uint32_t tr_a = tid >> 3u;
    const uint64_t num_groups = args.k >> 5u;

    uint2 pa[kAR];
    uint4 pb4 = make_uint4(0u, 0u, 0u, 0u);
    uint2 pb2 = make_uint2(0u, 0u);
    uint16_t ps = 0u;

    auto fetch = [&](uint64_t k0) {
        const uint64_t ka = k0 + lane_in_grp * 4u;
        #pragma unroll
        for (uint32_t i = 0u; i < kAR; ++i) {
            uint32_t r = r0 + tr_a + i * kARS;
            if (r >= args.rows) r = args.rows - 1u;
            pa[i] = *reinterpret_cast<const uint2*>(
                input_base + static_cast<uint64_t>(r) * args.input_stride + ka);
        }
        if constexpr (kThreads == 128u) {
            const uint32_t br = tid >> 1u;
            const uint32_t bk = (tid & 1u) * 16u;
            const uint64_t j = static_cast<uint64_t>(br >> 4u) * args.hidden + i0 + (br & 15u);
            pb4 = *reinterpret_cast<const uint4*>(up_codes + j * args.k + k0 + bk);
        } else {
            const uint32_t br = tid >> 2u;
            const uint32_t bk = (tid & 3u) * 8u;
            const uint64_t j = static_cast<uint64_t>(br >> 4u) * args.hidden + i0 + (br & 15u);
            pb2 = *reinterpret_cast<const uint2*>(up_codes + j * args.k + k0 + bk);
        }
        if (tid < kNt) {
            const uint64_t j = static_cast<uint64_t>(tid >> 4u) * args.hidden + i0 + (tid & 15u);
            ps = up_scales[j * num_groups + (k0 >> 5u)];
        }
    };

    float8_t acc[kHc];
    #pragma unroll
    for (uint32_t c = 0u; c < kHc; ++c) {
        acc[c] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t lane_lo = lane & 15u;
    const uint32_t k_half = lane >> 4u;
    const uint32_t a_row = wave * 16u + lane_lo;
    const uint32_t m_base = wave * 16u + k_half * 8u;

    fetch(0u);
    for (uint64_t k0 = 0u; k0 < args.k; k0 += kKt) {
        if (k0 > 0u) __syncthreads();
        #pragma unroll
        for (uint32_t i = 0u; i < kAR; ++i) {
            const uint32_t rl = tr_a + i * kARS;
            const float v0 = __uint_as_float((pa[i].x & 0xFFFFu) << 16u);
            const float v1 = __uint_as_float(pa[i].x & 0xFFFF0000u);
            const float v2 = __uint_as_float((pa[i].y & 0xFFFFu) << 16u);
            const float v3 = __uint_as_float(pa[i].y & 0xFFFF0000u);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor(amax, 1u, 8u));
            amax = fmaxf(amax, __shfl_xor(amax, 2u, 8u));
            amax = fmaxf(amax, __shfl_xor(amax, 4u, 8u));
            const bool nz = (amax > 0.0f && isfinite(amax));
            const float scale = nz ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = nz ? __fdividef(127.0f, amax) : 0.0f;
            *reinterpret_cast<uint32_t*>(&smem.gemm.sA[rl * kPitch + lane_in_grp * 4u]) =
                hc_pack_i8x4(v0, v1, v2, v3, inv);
            if (lane_in_grp == 0u) smem.gemm.sAS[rl] = scale;
        }
        if constexpr (kThreads == 128u) {
            const uint32_t br = tid >> 1u;
            const uint32_t bk = (tid & 1u) * 16u;
            *reinterpret_cast<uint2*>(&smem.gemm.sB[br * kPitch + bk]) =
                make_uint2(pb4.x, pb4.y);
            *reinterpret_cast<uint2*>(&smem.gemm.sB[br * kPitch + bk + 8u]) =
                make_uint2(pb4.z, pb4.w);
        } else {
            const uint32_t br = tid >> 2u;
            const uint32_t bk = (tid & 3u) * 8u;
            *reinterpret_cast<uint2*>(&smem.gemm.sB[br * kPitch + bk]) = pb2;
        }
        if (tid < kNt) smem.gemm.sWS[tid] = __half2float(__ushort_as_half(ps));
        __syncthreads();
        if (k0 + kKt < args.k) fetch(k0 + kKt);

        const uint2 av0 =
            *reinterpret_cast<const uint2*>(&smem.gemm.sA[a_row * kPitch + k_half * 8u]);
        const uint2 av1 =
            *reinterpret_cast<const uint2*>(&smem.gemm.sA[a_row * kPitch + 16u + k_half * 8u]);
        const i32x2_t af0{static_cast<int32_t>(av0.x), static_cast<int32_t>(av0.y)};
        const i32x2_t af1{static_cast<int32_t>(av1.x), static_cast<int32_t>(av1.y)};
        float as[8];
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) as[e] = smem.gemm.sAS[m_base + e];

        #pragma unroll
        for (uint32_t c = 0u; c < kHc; ++c) {
            const uint32_t b_row = c * 16u + lane_lo;
            const uint2 bv0 =
                *reinterpret_cast<const uint2*>(&smem.gemm.sB[b_row * kPitch + k_half * 8u]);
            const uint2 bv1 =
                *reinterpret_cast<const uint2*>(&smem.gemm.sB[b_row * kPitch + 16u + k_half * 8u]);
            const i32x2_t bf0{static_cast<int32_t>(bv0.x), static_cast<int32_t>(bv0.y)};
            const i32x2_t bf1{static_cast<int32_t>(bv1.x), static_cast<int32_t>(bv1.y)};
            i32x8_t step{0, 0, 0, 0, 0, 0, 0, 0};
            step = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                true, af0, true, bf0, step, false);
            step = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                true, af1, true, bf1, step, false);
            const float ws = smem.gemm.sWS[b_row];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                acc[c][e] = __builtin_fmaf(static_cast<float>(step[e]), ws * as[e], acc[c][e]);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t i = 0u; i < kNV; ++i) {
        const uint32_t idx = tid + i * kThreads;
        const uint32_t rl = idx / (kHc * 2u);
        const uint32_t rem = idx % (kHc * 2u);
        const uint32_t c = rem >> 1u;
        const uint32_t i8 = (rem & 1u) * 8u;
        const uint32_t r = r0 + rl;
        uint4 nv = make_uint4(0u, 0u, 0u, 0u);
        if (r < args.rows) {
            nv = *reinterpret_cast<const uint4*>(
                normed_base + static_cast<uint64_t>(r) * args.normed_stride +
                static_cast<uint64_t>(c) * args.hidden + i0 + i8);
        }
        *reinterpret_cast<uint4*>(&smem.norm[(rl * kHc + c) * kCh + i8]) = nv;
    }
    __syncthreads();

    const float inv_hc = 1.0f / static_cast<float>(kHc);
    const uint32_t e0 = 8u * (lane >> 4u);
    const uint32_t nn = lane & 15u;
    uint16_t out_vals[8];
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t rl = wave * 16u + e0 + e;
        float total = 0.0f;
        #pragma unroll
        for (uint32_t c = 0u; c < kHc; ++c) {
            const float g = bf16_round_f32(acc[c][e]);
            const float gate =
                (args.sigmoid_gate != 0u) ? (1.0f / (1.0f + __expf(-g))) : g;
            const float nv =
                hc_bits_load(static_cast<uint32_t>(smem.norm[(rl * kHc + c) * kCh + nn]));
            total = __fmaf_rn(gate, nv, total);
        }
        out_vals[e] = static_cast<uint16_t>(hc_bits_store(total * inv_hc));
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t rl = wave * 16u + e0 + e;
        smem.norm[rl * kCh + nn] = out_vals[e];
    }
    __syncthreads();

    const uint32_t out_rl = tid >> 1u;
    const uint32_t out_i8 = (tid & 1u) * 8u;
    const uint32_t out_r = r0 + out_rl;
    if (out_r < args.rows) {
        *reinterpret_cast<uint4*>(
            out_base + static_cast<uint64_t>(out_r) * args.output_stride + i0 + out_i8) =
            *reinterpret_cast<const uint4*>(&smem.norm[out_rl * kCh + out_i8]);
    }
#else
    (void)args;
#endif
}

template <uint32_t kHc, uint32_t kRowsTile, uint32_t kKt>
__global__ __launch_bounds__((kRowsTile / 16u) * 32u, 2) void hyper_up_mix_wide_w8a8_pq_kernel(
    HyperUpMixArgs args) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr uint32_t kCh = 16u;
    constexpr uint32_t kNt = kHc * kCh;
    constexpr uint32_t kGroups = kKt / 32u;
    constexpr uint32_t kPitch = kKt + 8u;
    constexpr uint32_t kWaves = kRowsTile / 16u;
    constexpr uint32_t kThreads = kWaves * 32u;
    constexpr uint32_t kChunks = kKt / 16u;
    constexpr uint32_t kAIters = (kRowsTile * kChunks + kThreads - 1u) / kThreads;
    constexpr uint32_t kBIters = (kNt * kChunks + kThreads - 1u) / kThreads;
    constexpr uint32_t kASIters = (kRowsTile * kGroups + kThreads - 1u) / kThreads;
    constexpr uint32_t kWSIters = (kNt * kGroups + kThreads - 1u) / kThreads;
    constexpr uint32_t kNV = (kRowsTile * kHc * (kCh / 8u)) / kThreads;

    static_assert(kWaves * 16u == kRowsTile);
    static_assert((kRowsTile * kHc * (kCh / 8u)) % kThreads == 0u);

    union alignas(16) SharedBuf {
        struct {
            uint8_t sA[kRowsTile * kPitch];
            uint8_t sB[kNt * kPitch];
            float sAS[kRowsTile * kGroups];
            float sWS[kNt * kGroups];
        } gemm;
        uint16_t norm[kRowsTile * kHc * kCh];
    };
    __shared__ SharedBuf smem;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t khalf = lane >> 4u;
    const uint32_t r0 = blockIdx.y * kRowsTile;
    const uint32_t i0 = blockIdx.x * kCh;
    if (r0 >= args.rows || i0 >= args.hidden) return;

    const uint8_t* act_codes = static_cast<const uint8_t*>(args.input);
    const float* act_scales = args.act_scales;
    const uint8_t* up_codes = static_cast<const uint8_t*>(args.up_weight);
    const uint16_t* up_scales = static_cast<const uint16_t*>(args.up_scales);
    const shelf::bf16_t* normed_base = static_cast<const shelf::bf16_t*>(args.normed);
    shelf::bf16_t* out_base = static_cast<shelf::bf16_t*>(args.output);
    const uint32_t total_groups = args.k >> 5u;

    uint4 pa[kAIters];
    uint4 pb[kBIters];
    float psa[kASIters];
    uint16_t psw[kWSIters];

    auto fetch = [&](uint32_t k0) {
        const uint32_t g0 = k0 >> 5u;
        #pragma unroll
        for (uint32_t i = 0u; i < kAIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kRowsTile * kChunks) {
                const uint32_t rl = idx / kChunks;
                const uint32_t kc = (idx % kChunks) * 16u;
                uint32_t rg = r0 + rl;
                if (rg >= args.rows) rg = args.rows - 1u;
                pa[i] = (k0 + kc < args.k)
                            ? *reinterpret_cast<const uint4*>(
                                  act_codes + static_cast<uint64_t>(rg) * args.input_stride + k0 +
                                  kc)
                            : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kBIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kNt * kChunks) {
                const uint32_t nl = idx / kChunks;
                const uint32_t kc = (idx % kChunks) * 16u;
                const uint64_t j = static_cast<uint64_t>(nl >> 4u) * args.hidden + i0 + (nl & 15u);
                pb[i] = (k0 + kc < args.k)
                            ? *reinterpret_cast<const uint4*>(up_codes + j * args.k + k0 + kc)
                            : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kASIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kRowsTile * kGroups) {
                uint32_t rg = r0 + (idx / kGroups);
                if (rg >= args.rows) rg = args.rows - 1u;
                const uint32_t gg = g0 + (idx % kGroups);
                psa[i] = (gg < total_groups)
                             ? act_scales[static_cast<uint64_t>(rg) * args.act_scales_stride + gg]
                             : 0.0f;
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kWSIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kNt * kGroups) {
                const uint32_t nl = idx / kGroups;
                const uint32_t gg = g0 + (idx % kGroups);
                const uint64_t j = static_cast<uint64_t>(nl >> 4u) * args.hidden + i0 + (nl & 15u);
                psw[i] = (gg < total_groups) ? up_scales[j * total_groups + gg] : 0u;
            }
        }
    };

    float8_t acc[kHc];
    #pragma unroll
    for (uint32_t c = 0u; c < kHc; ++c) {
        acc[c] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t a_row = wave * 16u + lane16;
    const uint32_t m_base = wave * 16u + khalf * 8u;

    fetch(0u);
    for (uint32_t k0 = 0u; k0 < args.k; k0 += kKt) {
        if (k0 > 0u) __syncthreads();
        #pragma unroll
        for (uint32_t i = 0u; i < kAIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kRowsTile * kChunks) {
                uint8_t* dst = smem.gemm.sA + (idx / kChunks) * kPitch + (idx % kChunks) * 16u;
                *reinterpret_cast<uint2*>(dst) = make_uint2(pa[i].x, pa[i].y);
                *reinterpret_cast<uint2*>(dst + 8u) = make_uint2(pa[i].z, pa[i].w);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kBIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kNt * kChunks) {
                uint8_t* dst = smem.gemm.sB + (idx / kChunks) * kPitch + (idx % kChunks) * 16u;
                *reinterpret_cast<uint2*>(dst) = make_uint2(pb[i].x, pb[i].y);
                *reinterpret_cast<uint2*>(dst + 8u) = make_uint2(pb[i].z, pb[i].w);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kASIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kRowsTile * kGroups) smem.gemm.sAS[idx] = psa[i];
        }
        #pragma unroll
        for (uint32_t i = 0u; i < kWSIters; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < kNt * kGroups) smem.gemm.sWS[idx] = __half2float(__ushort_as_half(psw[i]));
        }
        __syncthreads();
        if (k0 + kKt < args.k) fetch(k0 + kKt);

        #pragma unroll
        for (uint32_t g = 0u; g < kGroups; ++g) {
            const uint32_t gk = g * 32u;
            const uint2 av0 =
                *reinterpret_cast<const uint2*>(smem.gemm.sA + a_row * kPitch + gk + khalf * 8u);
            const uint2 av1 = *reinterpret_cast<const uint2*>(
                smem.gemm.sA + a_row * kPitch + gk + 16u + khalf * 8u);
            const i32x2_t af0{static_cast<int32_t>(av0.x), static_cast<int32_t>(av0.y)};
            const i32x2_t af1{static_cast<int32_t>(av1.x), static_cast<int32_t>(av1.y)};
            float as[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) as[e] = smem.gemm.sAS[(m_base + e) * kGroups + g];

            #pragma unroll
            for (uint32_t c = 0u; c < kHc; ++c) {
                const uint32_t b_row = c * 16u + lane16;
                const uint2 bv0 = *reinterpret_cast<const uint2*>(
                    smem.gemm.sB + b_row * kPitch + gk + khalf * 8u);
                const uint2 bv1 = *reinterpret_cast<const uint2*>(
                    smem.gemm.sB + b_row * kPitch + gk + 16u + khalf * 8u);
                const i32x2_t bf0{static_cast<int32_t>(bv0.x), static_cast<int32_t>(bv0.y)};
                const i32x2_t bf1{static_cast<int32_t>(bv1.x), static_cast<int32_t>(bv1.y)};
                i32x8_t step{0, 0, 0, 0, 0, 0, 0, 0};
                step = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, af0, true, bf0, step, false);
                step = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, af1, true, bf1, step, false);
                const float ws = smem.gemm.sWS[b_row * kGroups + g];
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    acc[c][e] = __builtin_fmaf(static_cast<float>(step[e]), ws * as[e], acc[c][e]);
                }
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t i = 0u; i < kNV; ++i) {
        const uint32_t idx = tid + i * kThreads;
        const uint32_t rl = idx / (kHc * 2u);
        const uint32_t rem = idx % (kHc * 2u);
        const uint32_t c = rem >> 1u;
        const uint32_t i8 = (rem & 1u) * 8u;
        const uint32_t r = r0 + rl;
        uint4 nv = make_uint4(0u, 0u, 0u, 0u);
        if (r < args.rows) {
            nv = *reinterpret_cast<const uint4*>(
                normed_base + static_cast<uint64_t>(r) * args.normed_stride +
                static_cast<uint64_t>(c) * args.hidden + i0 + i8);
        }
        *reinterpret_cast<uint4*>(&smem.norm[(rl * kHc + c) * kCh + i8]) = nv;
    }
    __syncthreads();

    const float inv_hc = 1.0f / static_cast<float>(kHc);
    const uint32_t e0 = 8u * khalf;
    uint16_t out_vals[8];
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t rl = wave * 16u + e0 + e;
        float total = 0.0f;
        #pragma unroll
        for (uint32_t c = 0u; c < kHc; ++c) {
            const float g = bf16_round_f32(acc[c][e]);
            const float gate =
                (args.sigmoid_gate != 0u) ? (1.0f / (1.0f + __expf(-g))) : g;
            const float nv =
                hc_bits_load(static_cast<uint32_t>(smem.norm[(rl * kHc + c) * kCh + lane16]));
            total = __fmaf_rn(gate, nv, total);
        }
        out_vals[e] = static_cast<uint16_t>(hc_bits_store(total * inv_hc));
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t rl = wave * 16u + e0 + e;
        smem.norm[rl * kCh + lane16] = out_vals[e];
    }
    __syncthreads();

    const uint32_t out_rl = tid >> 1u;
    const uint32_t out_i8 = (tid & 1u) * 8u;
    const uint32_t out_r = r0 + out_rl;
    if (out_r < args.rows) {
        *reinterpret_cast<uint4*>(
            out_base + static_cast<uint64_t>(out_r) * args.output_stride + i0 + out_i8) =
            *reinterpret_cast<const uint4*>(&smem.norm[out_rl * kCh + out_i8]);
    }
#else
    (void)args;
#endif
}

__global__ __launch_bounds__(kBlock) void hyper_inject_kernel(HyperInjectArgs args) {
    const uint32_t row = blockIdx.x;
    const shelf::bf16_t* input = static_cast<const shelf::bf16_t*>(args.input) +
                                 static_cast<std::uint64_t>(row) * args.input_stride;
    shelf::bf16_t* output = static_cast<shelf::bf16_t*>(args.output) +
                            static_cast<std::uint64_t>(row) * args.output_stride;
    for (uint32_t h = threadIdx.x; h < args.hc; h += blockDim.x) {
        const float x = bf16_load(input + h) * args.inverse_hc;
        output[h] = bf16_store(args.scale / (1.0f + __expf(-x)));
    }
}

__global__ __launch_bounds__(kBlock) void hyper_apply_kernel(HyperApplyArgs args) {
    const uint32_t row = blockIdx.x;
    const shelf::bf16_t* raw = static_cast<const shelf::bf16_t*>(args.raw) +
                               static_cast<std::uint64_t>(row) * args.raw_stride;
    const shelf::bf16_t* y = static_cast<const shelf::bf16_t*>(args.y) +
                             static_cast<std::uint64_t>(row) * args.y_stride;
    const shelf::bf16_t* injection = static_cast<const shelf::bf16_t*>(args.injection) +
                                     static_cast<std::uint64_t>(row) * args.injection_stride;
    shelf::bf16_t* output = static_cast<shelf::bf16_t*>(args.output) +
                            static_cast<std::uint64_t>(row) * args.output_stride;
    const uint32_t width = args.hc * args.hidden;
    for (uint32_t index = threadIdx.x; index < width; index += blockDim.x) {
        const uint32_t h = index / args.hidden;
        const uint32_t i = index % args.hidden;
        const float value = bf16_load(raw + index) +
                            bf16_load(y + i) * bf16_load(injection + h);
        output[index] = bf16_store(value);
    }
}

__global__ __launch_bounds__(kBlock) void hyper_apply_vec_kernel(HyperApplyArgs args) {
    const uint32_t row = blockIdx.x;
    const shelf::bf16_t* raw = static_cast<const shelf::bf16_t*>(args.raw) +
                               static_cast<std::uint64_t>(row) * args.raw_stride;
    const shelf::bf16_t* y = static_cast<const shelf::bf16_t*>(args.y) +
                             static_cast<std::uint64_t>(row) * args.y_stride;
    const shelf::bf16_t* injection = static_cast<const shelf::bf16_t*>(args.injection) +
                                     static_cast<std::uint64_t>(row) * args.injection_stride;
    shelf::bf16_t* output = static_cast<shelf::bf16_t*>(args.output) +
                            static_cast<std::uint64_t>(row) * args.output_stride;
    const uint32_t chunks = (args.hc * args.hidden) / 8u;
    for (uint32_t chunk = threadIdx.x; chunk < chunks; chunk += blockDim.x) {
        const uint32_t index = chunk * 8u;
        const uint32_t h = index / args.hidden;
        const uint32_t i = index % args.hidden;
        const float gate = bf16_load(injection + h);
        const uint4 rv = *reinterpret_cast<const uint4*>(raw + index);
        const uint4 yv = *reinterpret_cast<const uint4*>(y + i);
        const uint32_t rw[4] = {rv.x, rv.y, rv.z, rv.w};
        const uint32_t yw[4] = {yv.x, yv.y, yv.z, yv.w};
        uint32_t ow[4];
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const float a0 = hc_bits_load(rw[p] & 0xFFFFu);
            const float a1 = hc_bits_load(rw[p] >> 16u);
            const float b0 = hc_bits_load(yw[p] & 0xFFFFu);
            const float b1 = hc_bits_load(yw[p] >> 16u);
            ow[p] = hc_bits_store(a0 + gate * b0) |
                    (hc_bits_store(a1 + gate * b1) << 16u);
        }
        *reinterpret_cast<uint4*>(output + index) = uint4{ow[0], ow[1], ow[2], ow[3]};
    }
}

__device__ __forceinline__ detail::RmsF32x4 load_bf16_x4_scalar(const detail::bf16* p,
                                                                 uint32_t count) {
    detail::RmsF32x4 r;
    r.x0 = count > 0u ? __bfloat162float(p[0]) : 0.0f;
    r.x1 = count > 1u ? __bfloat162float(p[1]) : 0.0f;
    r.x2 = count > 2u ? __bfloat162float(p[2]) : 0.0f;
    r.x3 = count > 3u ? __bfloat162float(p[3]) : 0.0f;
    return r;
}

template <uint32_t kBlockThreads, bool kQuantInt8G32>
__device__ __forceinline__ void hyper_apply_rmsnorm_body(
    HyperApplyRmsNormArgs args) {
    const uint32_t work = blockIdx.x;
    const uint32_t row = work / args.hc;
    const uint32_t h = work - row * args.hc;
    const uint32_t tid = threadIdx.x;
    const uint32_t g0 = h * args.hidden;

    const detail::bf16* raw_ptr = reinterpret_cast<const detail::bf16*>(args.raw) +
                                  static_cast<size_t>(row) * args.raw_stride + g0;
    const detail::bf16* y_ptr = reinterpret_cast<const detail::bf16*>(args.y) +
                                static_cast<size_t>(row) * args.y_stride;
    const detail::bf16* inj_ptr = reinterpret_cast<const detail::bf16*>(args.injection) +
                                  static_cast<size_t>(row) * args.injection_stride + h;
    detail::bf16* apply_ptr = reinterpret_cast<detail::bf16*>(args.apply_output) +
                              static_cast<size_t>(row) * args.apply_output_stride + g0;
    detail::bf16* norm_ptr = reinterpret_cast<detail::bf16*>(args.norm_output) +
                             static_cast<size_t>(row) * args.norm_output_stride + g0;
    const detail::bf16* weight_ptr = reinterpret_cast<const detail::bf16*>(args.weight) + g0;
    uint8_t* qcode_ptr = nullptr;
    float* qscale_ptr = nullptr;
    if constexpr (kQuantInt8G32) {
        qcode_ptr = static_cast<uint8_t*>(args.quant_codes) +
                    static_cast<size_t>(row) * args.quant_codes_stride + g0;
        qscale_ptr = args.quant_scales +
                     static_cast<size_t>(row) * args.quant_scales_stride + (g0 >> 5u);
    }

    const bool raw_aligned = (reinterpret_cast<uintptr_t>(raw_ptr) & 7u) == 0u;
    const bool y_aligned = (reinterpret_cast<uintptr_t>(y_ptr) & 7u) == 0u;
    const bool apply_aligned = (reinterpret_cast<uintptr_t>(apply_ptr) & 7u) == 0u;
    const bool norm_aligned = (reinterpret_cast<uintptr_t>(norm_ptr) & 7u) == 0u;
    const bool weight_aligned = (reinterpret_cast<uintptr_t>(weight_ptr) & 7u) == 0u;

    const float gate = __bfloat162float(*inj_ptr);

    __shared__ float wave_sums[8];
    detail::RmsF32x4 c0{};
    detail::RmsF32x4 c1{};
    detail::RmsF32x4 c2{};
    detail::RmsF32x4 c3{};
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint32_t chunk = 0u;

    for (size_t base = tid * 4u; base < args.hidden; base += kBlockThreads * 4u, ++chunk) {
        const bool full = (base + 4u <= args.hidden);
        detail::RmsF32x4 r;
        detail::RmsF32x4 yv;
        if (full) {
            r = raw_aligned ? detail::rms_load_bf16_x4(raw_ptr + base)
                            : load_bf16_x4_scalar(raw_ptr + base, 4u);
            yv = y_aligned ? detail::rms_load_bf16_x4(y_ptr + base)
                           : load_bf16_x4_scalar(y_ptr + base, 4u);
        } else {
            const uint32_t rem = args.hidden - base;
            r = load_bf16_x4_scalar(raw_ptr + base, rem);
            yv = load_bf16_x4_scalar(y_ptr + base, rem);
        }

        detail::RmsF32x4 x;
        if (full) {
            alignas(8) detail::bf16 ab[4];
            ab[0] = __float2bfloat16(r.x0 + gate * yv.x0);
            ab[1] = __float2bfloat16(r.x1 + gate * yv.x1);
            ab[2] = __float2bfloat16(r.x2 + gate * yv.x2);
            ab[3] = __float2bfloat16(r.x3 + gate * yv.x3);
            if (apply_aligned) {
                *reinterpret_cast<uint64_t*>(apply_ptr + base) =
                    *reinterpret_cast<const uint64_t*>(ab);
            } else {
                apply_ptr[base + 0u] = ab[0];
                apply_ptr[base + 1u] = ab[1];
                apply_ptr[base + 2u] = ab[2];
                apply_ptr[base + 3u] = ab[3];
            }
            x.x0 = __bfloat162float(ab[0]);
            x.x1 = __bfloat162float(ab[1]);
            x.x2 = __bfloat162float(ab[2]);
            x.x3 = __bfloat162float(ab[3]);
        } else {
            const detail::bf16 b0 =
                base + 0u < args.hidden ? __float2bfloat16(r.x0 + gate * yv.x0) : detail::bf16{};
            const detail::bf16 b1 =
                base + 1u < args.hidden ? __float2bfloat16(r.x1 + gate * yv.x1) : detail::bf16{};
            const detail::bf16 b2 =
                base + 2u < args.hidden ? __float2bfloat16(r.x2 + gate * yv.x2) : detail::bf16{};
            const detail::bf16 b3 =
                base + 3u < args.hidden ? __float2bfloat16(r.x3 + gate * yv.x3) : detail::bf16{};
            if (base + 0u < args.hidden) apply_ptr[base + 0u] = b0;
            if (base + 1u < args.hidden) apply_ptr[base + 1u] = b1;
            if (base + 2u < args.hidden) apply_ptr[base + 2u] = b2;
            if (base + 3u < args.hidden) apply_ptr[base + 3u] = b3;
            x.x0 = base + 0u < args.hidden ? __bfloat162float(b0) : 0.0f;
            x.x1 = base + 1u < args.hidden ? __bfloat162float(b1) : 0.0f;
            x.x2 = base + 2u < args.hidden ? __bfloat162float(b2) : 0.0f;
            x.x3 = base + 3u < args.hidden ? __bfloat162float(b3) : 0.0f;
        }
        if (chunk == 0u) c0 = x;
        else if (chunk == 1u) c1 = x;
        else if (chunk == 2u) c2 = x;
        else if (chunk == 3u) c3 = x;
        detail::rms_accumulate_squares(x, sum0, sum1);
    }

    const float inv = detail::rms_block_inverse_safe(
        sum0 + sum1, wave_sums, args.hidden, args.eps,
        [&](size_t base, uint32_t) -> detail::RmsF32x4 {
            const bool full = (base + 4u <= args.hidden);
            if (full && apply_aligned) return detail::rms_load_bf16_x4(apply_ptr + base);
            return load_bf16_x4_scalar(apply_ptr + base, full ? 4u : (args.hidden - base));
        });
    chunk = 0u;

    for (size_t base = tid * 4u; base < args.hidden; base += kBlockThreads * 4u, ++chunk) {
        const bool full = (base + 4u <= args.hidden);
        detail::RmsF32x4 x;
        if (chunk == 0u) {
            x = c0;
        } else if (chunk == 1u) {
            x = c1;
        } else if (chunk == 2u) {
            x = c2;
        } else if (chunk == 3u) {
            x = c3;
        } else if (full && apply_aligned) {
            x = detail::rms_load_bf16_x4(apply_ptr + base);
        } else {
            x = load_bf16_x4_scalar(apply_ptr + base, full ? 4u : (args.hidden - base));
        }

        detail::RmsF32x4 w;
        if (full && weight_aligned) {
            w = detail::rms_load_bf16_x4(weight_ptr + base);
        } else {
            w = load_bf16_x4_scalar(weight_ptr + base, full ? 4u : (args.hidden - base));
        }

        if (full) {
            detail::RmsF32x4 outv;
            outv.x0 = (x.x0 * inv) * (1.0f + w.x0);
            outv.x1 = (x.x1 * inv) * (1.0f + w.x1);
            outv.x2 = (x.x2 * inv) * (1.0f + w.x2);
            outv.x3 = (x.x3 * inv) * (1.0f + w.x3);
            if constexpr (kQuantInt8G32) {
                alignas(8) detail::bf16 nb[4];
                nb[0] = __float2bfloat16(outv.x0);
                nb[1] = __float2bfloat16(outv.x1);
                nb[2] = __float2bfloat16(outv.x2);
                nb[3] = __float2bfloat16(outv.x3);
                if (norm_aligned) {
                    *reinterpret_cast<uint64_t*>(norm_ptr + base) =
                        *reinterpret_cast<const uint64_t*>(nb);
                } else {
                    norm_ptr[base + 0u] = nb[0];
                    norm_ptr[base + 1u] = nb[1];
                    norm_ptr[base + 2u] = nb[2];
                    norm_ptr[base + 3u] = nb[3];
                }
                const float q0 = __bfloat162float(nb[0]);
                const float q1 = __bfloat162float(nb[1]);
                const float q2 = __bfloat162float(nb[2]);
                const float q3 = __bfloat162float(nb[3]);
                float amax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
                amax = fmaxf(amax, __shfl_xor(amax, 1u, 8u));
                amax = fmaxf(amax, __shfl_xor(amax, 2u, 8u));
                amax = fmaxf(amax, __shfl_xor(amax, 4u, 8u));
                const bool nz = (amax > 0.0f && isfinite(amax));
                const float scale = nz ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv_s = nz ? __fdividef(127.0f, amax) : 0.0f;
                *reinterpret_cast<uint32_t*>(qcode_ptr + base) =
                    hc_pack_i8x4(q0, q1, q2, q3, inv_s);
                if ((tid & 7u) == 0u) qscale_ptr[base >> 5u] = scale;
            } else {
                if (norm_aligned) {
                    detail::rms_store_bf16_x4(norm_ptr + base, outv);
                } else {
                    norm_ptr[base + 0u] = __float2bfloat16(outv.x0);
                    norm_ptr[base + 1u] = __float2bfloat16(outv.x1);
                    norm_ptr[base + 2u] = __float2bfloat16(outv.x2);
                    norm_ptr[base + 3u] = __float2bfloat16(outv.x3);
                }
            }
        } else {
            if (base + 0u < args.hidden) {
                norm_ptr[base + 0u] = __float2bfloat16((x.x0 * inv) * (1.0f + w.x0));
            }
            if (base + 1u < args.hidden) {
                norm_ptr[base + 1u] = __float2bfloat16((x.x1 * inv) * (1.0f + w.x1));
            }
            if (base + 2u < args.hidden) {
                norm_ptr[base + 2u] = __float2bfloat16((x.x2 * inv) * (1.0f + w.x2));
            }
            if (base + 3u < args.hidden) {
                norm_ptr[base + 3u] = __float2bfloat16((x.x3 * inv) * (1.0f + w.x3));
            }
        }
    }
}

template <uint32_t kBlockThreads, bool kQuantInt8G32>
__global__ __launch_bounds__(kBlockThreads) void hyper_apply_rmsnorm_kernel(
    HyperApplyRmsNormArgs args) {
    hyper_apply_rmsnorm_body<kBlockThreads, kQuantInt8G32>(args);
}

template <bool kQuantInt8G32, bool kWithInject>
__global__ __launch_bounds__(256) void hyper_apply_rmsnorm_hc4_single_kernel(
    HyperApplyRmsNormArgs args) {
    constexpr uint32_t kHc = 4u;
    const uint32_t row = blockIdx.x;
    if (row >= args.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t b0 = tid * 4u;
    const uint32_t b1 = b0 + 1024u;
    const bool active0 = b0 < args.hidden;
    const bool active1 = b1 < args.hidden;
    const size_t width = static_cast<size_t>(kHc) * args.hidden;

    __shared__ float wave_sums[kHc][8];
    __shared__ float s_inv[kHc];
    __shared__ uint32_t s_rescale[kHc];

    const shelf::bf16_t* raw_row =
        static_cast<const shelf::bf16_t*>(args.raw) + static_cast<size_t>(row) * args.raw_stride;
    const shelf::bf16_t* y_row =
        static_cast<const shelf::bf16_t*>(args.y) + static_cast<size_t>(row) * args.y_stride;
    const shelf::bf16_t* inj_row =
        static_cast<const shelf::bf16_t*>(args.injection) +
        static_cast<size_t>(row) * args.injection_stride;
    shelf::bf16_t* apply_row =
        static_cast<shelf::bf16_t*>(args.apply_output) +
        static_cast<size_t>(row) * args.apply_output_stride;

    float inj[kHc];
    #pragma unroll
    for (uint32_t h = 0u; h < kHc; ++h) inj[h] = bf16_load(inj_row + h);

    float y0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float y1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active0) {
        const uint2 yp = *reinterpret_cast<const uint2*>(y_row + b0);
        y0[0] = hc_bits_load(yp.x & 0xFFFFu);
        y0[1] = hc_bits_load(yp.x >> 16u);
        y0[2] = hc_bits_load(yp.y & 0xFFFFu);
        y0[3] = hc_bits_load(yp.y >> 16u);
    }
    if (active1) {
        const uint2 yp = *reinterpret_cast<const uint2*>(y_row + b1);
        y1[0] = hc_bits_load(yp.x & 0xFFFFu);
        y1[1] = hc_bits_load(yp.x >> 16u);
        y1[2] = hc_bits_load(yp.y & 0xFFFFu);
        y1[3] = hc_bits_load(yp.y >> 16u);
    }

    uint2 av0[kHc];
    uint2 av1[kHc];
    float sum0[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum1[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t h = 0u; h < kHc; ++h) {
        const size_t h_off = static_cast<size_t>(h) * args.hidden;
        if (active0) {
            const uint2 rv = *reinterpret_cast<const uint2*>(raw_row + h_off + b0);
            const uint32_t c0 = hc_bits_store(hc_bits_load(rv.x & 0xFFFFu) + inj[h] * y0[0]);
            const uint32_t c1 = hc_bits_store(hc_bits_load(rv.x >> 16u) + inj[h] * y0[1]);
            const uint32_t c2 = hc_bits_store(hc_bits_load(rv.y & 0xFFFFu) + inj[h] * y0[2]);
            const uint32_t c3 = hc_bits_store(hc_bits_load(rv.y >> 16u) + inj[h] * y0[3]);
            av0[h] = make_uint2(c0 | (c1 << 16u), c2 | (c3 << 16u));
            *reinterpret_cast<uint2*>(apply_row + h_off + b0) = av0[h];
            const float f0 = hc_bits_load(c0);
            const float f1 = hc_bits_load(c1);
            const float f2 = hc_bits_load(c2);
            const float f3 = hc_bits_load(c3);
            sum0[h] = __fmaf_rn(f0, f0, sum0[h]);
            sum1[h] = __fmaf_rn(f1, f1, sum1[h]);
            sum0[h] = __fmaf_rn(f2, f2, sum0[h]);
            sum1[h] = __fmaf_rn(f3, f3, sum1[h]);
        }
        if (active1) {
            const uint2 rv = *reinterpret_cast<const uint2*>(raw_row + h_off + b1);
            const uint32_t c0 = hc_bits_store(hc_bits_load(rv.x & 0xFFFFu) + inj[h] * y1[0]);
            const uint32_t c1 = hc_bits_store(hc_bits_load(rv.x >> 16u) + inj[h] * y1[1]);
            const uint32_t c2 = hc_bits_store(hc_bits_load(rv.y & 0xFFFFu) + inj[h] * y1[2]);
            const uint32_t c3 = hc_bits_store(hc_bits_load(rv.y >> 16u) + inj[h] * y1[3]);
            av1[h] = make_uint2(c0 | (c1 << 16u), c2 | (c3 << 16u));
            *reinterpret_cast<uint2*>(apply_row + h_off + b1) = av1[h];
            const float f0 = hc_bits_load(c0);
            const float f1 = hc_bits_load(c1);
            const float f2 = hc_bits_load(c2);
            const float f3 = hc_bits_load(c3);
            sum0[h] = __fmaf_rn(f0, f0, sum0[h]);
            sum1[h] = __fmaf_rn(f1, f1, sum1[h]);
            sum0[h] = __fmaf_rn(f2, f2, sum0[h]);
            sum1[h] = __fmaf_rn(f3, f3, sum1[h]);
        }
    }

    #pragma unroll
    for (uint32_t h = 0u; h < kHc; ++h) {
        const float wsum = detail::rms_wave_reduce_sum(sum0[h] + sum1[h]);
        if (lane == 0u) wave_sums[h][wave] = wsum;
    }
    detail::lds_barrier();
    if (wave == 0u) {
        #pragma unroll
        for (uint32_t h = 0u; h < kHc; ++h) {
            float total = lane < 8u ? wave_sums[h][lane] : 0.0f;
            total = detail::rms_wave_reduce_sum(total);
            if (lane == 0u) {
                s_rescale[h] = detail::rms_needs_scaling(total, args.hidden, args.eps) ? 1u : 0u;
                s_inv[h] = rsqrtf(total / static_cast<float>(args.hidden) + args.eps);
            }
        }
    }
    detail::lds_barrier();

    const uint32_t any_rescale = s_rescale[0] | s_rescale[1] | s_rescale[2] | s_rescale[3];
    if (__builtin_expect(any_rescale != 0u, 0)) {
        for (uint32_t h = 0u; h < kHc; ++h) {
            if (s_rescale[h] == 0u) continue;
            float lmax = 0.0f;
            if (active0) {
                lmax = fmaxf(lmax, fabsf(hc_bits_load(av0[h].x & 0xFFFFu)));
                lmax = fmaxf(lmax, fabsf(hc_bits_load(av0[h].x >> 16u)));
                lmax = fmaxf(lmax, fabsf(hc_bits_load(av0[h].y & 0xFFFFu)));
                lmax = fmaxf(lmax, fabsf(hc_bits_load(av0[h].y >> 16u)));
            }
            if (active1) {
                lmax = fmaxf(lmax, fabsf(hc_bits_load(av1[h].x & 0xFFFFu)));
                lmax = fmaxf(lmax, fabsf(hc_bits_load(av1[h].x >> 16u)));
                lmax = fmaxf(lmax, fabsf(hc_bits_load(av1[h].y & 0xFFFFu)));
                lmax = fmaxf(lmax, fabsf(hc_bits_load(av1[h].y >> 16u)));
            }
            const float max_abs =
                detail::rms_scale(detail::rms_block_reduce_max(lmax, wave_sums[0]), args.eps);
            if (isfinite(max_abs) && max_abs > 0.0f) {
                float ss0 = 0.0f;
                float ss1 = 0.0f;
                if (active0) {
                    const float x0 = hc_bits_load(av0[h].x & 0xFFFFu) / max_abs;
                    const float x1 = hc_bits_load(av0[h].x >> 16u) / max_abs;
                    const float x2 = hc_bits_load(av0[h].y & 0xFFFFu) / max_abs;
                    const float x3 = hc_bits_load(av0[h].y >> 16u) / max_abs;
                    ss0 = __fmaf_rn(x0, x0, ss0);
                    ss1 = __fmaf_rn(x1, x1, ss1);
                    ss0 = __fmaf_rn(x2, x2, ss0);
                    ss1 = __fmaf_rn(x3, x3, ss1);
                }
                if (active1) {
                    const float x0 = hc_bits_load(av1[h].x & 0xFFFFu) / max_abs;
                    const float x1 = hc_bits_load(av1[h].x >> 16u) / max_abs;
                    const float x2 = hc_bits_load(av1[h].y & 0xFFFFu) / max_abs;
                    const float x3 = hc_bits_load(av1[h].y >> 16u) / max_abs;
                    ss0 = __fmaf_rn(x0, x0, ss0);
                    ss1 = __fmaf_rn(x1, x1, ss1);
                    ss0 = __fmaf_rn(x2, x2, ss0);
                    ss1 = __fmaf_rn(x3, x3, ss1);
                }
                const float stotal = detail::rms_block_reduce_sum(ss0 + ss1, wave_sums[0]);
                if (tid == 0u) {
                    const float seps = (args.eps / max_abs) / max_abs;
                    s_inv[h] = rsqrtf(stotal / static_cast<float>(args.hidden) + seps) / max_abs;
                }
            }
            detail::lds_barrier();
        }
    }

    float inj_acc[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
    shelf::bf16_t* norm_row =
        static_cast<shelf::bf16_t*>(args.norm_output) +
        static_cast<size_t>(row) * args.norm_output_stride;
    const shelf::bf16_t* weight_base = static_cast<const shelf::bf16_t*>(args.weight);
    uint8_t* qcode_row = nullptr;
    float* qscale_row = nullptr;
    if constexpr (kQuantInt8G32) {
        qcode_row = static_cast<uint8_t*>(args.quant_codes) +
                    static_cast<size_t>(row) * args.quant_codes_stride;
        qscale_row = args.quant_scales + static_cast<size_t>(row) * args.quant_scales_stride;
    }
    const shelf::bf16_t* inj_weight_base =
        static_cast<const shelf::bf16_t*>(args.inject_weight);

    auto emit_chunk = [&](uint32_t h, uint2 av, uint32_t base) __attribute__((always_inline)) {
        const size_t col = static_cast<size_t>(h) * args.hidden + base;
        const uint2 wv = *reinterpret_cast<const uint2*>(weight_base + col);
        const float inv = s_inv[h];
        const uint32_t n0 = hc_bits_store(
            (hc_bits_load(av.x & 0xFFFFu) * inv) * (1.0f + hc_bits_load(wv.x & 0xFFFFu)));
        const uint32_t n1 = hc_bits_store(
            (hc_bits_load(av.x >> 16u) * inv) * (1.0f + hc_bits_load(wv.x >> 16u)));
        const uint32_t n2 = hc_bits_store(
            (hc_bits_load(av.y & 0xFFFFu) * inv) * (1.0f + hc_bits_load(wv.y & 0xFFFFu)));
        const uint32_t n3 = hc_bits_store(
            (hc_bits_load(av.y >> 16u) * inv) * (1.0f + hc_bits_load(wv.y >> 16u)));
        *reinterpret_cast<uint2*>(norm_row + col) =
            make_uint2(n0 | (n1 << 16u), n2 | (n3 << 16u));
        if constexpr (kQuantInt8G32 || kWithInject) {
            const float q0 = hc_bits_load(n0);
            const float q1 = hc_bits_load(n1);
            const float q2 = hc_bits_load(n2);
            const float q3 = hc_bits_load(n3);
            if constexpr (kQuantInt8G32) {
                float amax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
                amax = fmaxf(amax, __shfl_xor(amax, 1u, 8u));
                amax = fmaxf(amax, __shfl_xor(amax, 2u, 8u));
                amax = fmaxf(amax, __shfl_xor(amax, 4u, 8u));
                const bool nz = (amax > 0.0f && isfinite(amax));
                const float scale = nz ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv_s = nz ? __fdividef(127.0f, amax) : 0.0f;
                *reinterpret_cast<uint32_t*>(qcode_row + col) =
                    hc_pack_i8x4(q0, q1, q2, q3, inv_s);
                if ((tid & 7u) == 0u) qscale_row[col >> 5u] = scale;
            }
            if constexpr (kWithInject) {
                #pragma unroll
                for (uint32_t r = 0u; r < kHc; ++r) {
                    const uint2 iw = *reinterpret_cast<const uint2*>(
                        inj_weight_base + static_cast<size_t>(r) * width + col);
                    inj_acc[r] = __fmaf_rn(__uint_as_float((iw.x & 0xFFFFu) << 16u), q0, inj_acc[r]);
                    inj_acc[r] = __fmaf_rn(__uint_as_float(iw.x & 0xFFFF0000u), q1, inj_acc[r]);
                    inj_acc[r] = __fmaf_rn(__uint_as_float((iw.y & 0xFFFFu) << 16u), q2, inj_acc[r]);
                    inj_acc[r] = __fmaf_rn(__uint_as_float(iw.y & 0xFFFF0000u), q3, inj_acc[r]);
                }
            }
        }
    };

    #pragma unroll
    for (uint32_t h = 0u; h < kHc; ++h) {
        if (active0) emit_chunk(h, av0[h], b0);
        if (active1) emit_chunk(h, av1[h], b1);
    }

    if constexpr (kWithInject) {
        #pragma unroll
        for (uint32_t r = 0u; r < kHc; ++r) {
            const float wsum = detail::rms_wave_reduce_sum(inj_acc[r]);
            if (lane == 0u) wave_sums[r][wave] = wsum;
        }
        detail::lds_barrier();
        if (wave == 0u) {
            shelf::bf16_t* inj_out =
                static_cast<shelf::bf16_t*>(args.inject_output) +
                static_cast<size_t>(row) * args.inject_output_stride;
            #pragma unroll
            for (uint32_t r = 0u; r < kHc; ++r) {
                float total = lane < 8u ? wave_sums[r][lane] : 0.0f;
                total = detail::rms_wave_reduce_sum(total);
                if (lane == 0u) inj_out[r] = bf16_store(total);
            }
        }
    }
}

template <uint32_t kBlockThreads>
__global__ __launch_bounds__(kBlockThreads) void rmsnorm_oneplus_quant_int8_g32_kernel(
    RmsNormQuantInt8G32Args args) {
    const uint32_t work = blockIdx.x;
    const uint32_t row = work / args.hc;
    const uint32_t h = work - row * args.hc;
    const uint32_t tid = threadIdx.x;
    const uint32_t g0 = h * args.hidden;

    const detail::bf16* in_ptr = reinterpret_cast<const detail::bf16*>(args.input) +
                                 static_cast<size_t>(row) * args.input_stride + g0;
    detail::bf16* norm_ptr = reinterpret_cast<detail::bf16*>(args.norm_output) +
                             static_cast<size_t>(row) * args.norm_output_stride + g0;
    const detail::bf16* weight_ptr = reinterpret_cast<const detail::bf16*>(args.weight) + g0;
    uint8_t* qcode_ptr = static_cast<uint8_t*>(args.quant_codes) +
                         static_cast<size_t>(row) * args.quant_codes_stride + g0;
    float* qscale_ptr = args.quant_scales +
                        static_cast<size_t>(row) * args.quant_scales_stride + (g0 >> 5u);

    const bool in_aligned = (reinterpret_cast<uintptr_t>(in_ptr) & 7u) == 0u;
    const bool norm_aligned = (reinterpret_cast<uintptr_t>(norm_ptr) & 7u) == 0u;
    const bool weight_aligned = (reinterpret_cast<uintptr_t>(weight_ptr) & 7u) == 0u;

    __shared__ float wave_sums[8];
    detail::RmsF32x4 c0{};
    detail::RmsF32x4 c1{};
    detail::RmsF32x4 c2{};
    detail::RmsF32x4 c3{};
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint32_t chunk = 0u;

    for (size_t base = tid * 4u; base < args.hidden; base += kBlockThreads * 4u, ++chunk) {
        const detail::RmsF32x4 x =
            in_aligned ? detail::rms_load_bf16_x4(in_ptr + base)
                       : load_bf16_x4_scalar(in_ptr + base, 4u);
        if (chunk == 0u) c0 = x;
        else if (chunk == 1u) c1 = x;
        else if (chunk == 2u) c2 = x;
        else if (chunk == 3u) c3 = x;
        detail::rms_accumulate_squares(x, sum0, sum1);
    }

    const float inv = detail::rms_block_inverse_safe(
        sum0 + sum1, wave_sums, args.hidden, args.eps,
        [&](size_t base, uint32_t) -> detail::RmsF32x4 {
            if (in_aligned) return detail::rms_load_bf16_x4(in_ptr + base);
            return load_bf16_x4_scalar(in_ptr + base, 4u);
        });
    chunk = 0u;

    for (size_t base = tid * 4u; base < args.hidden; base += kBlockThreads * 4u, ++chunk) {
        detail::RmsF32x4 x;
        if (chunk == 0u) x = c0;
        else if (chunk == 1u) x = c1;
        else if (chunk == 2u) x = c2;
        else if (chunk == 3u) x = c3;
        else if (in_aligned) x = detail::rms_load_bf16_x4(in_ptr + base);
        else x = load_bf16_x4_scalar(in_ptr + base, 4u);

        const detail::RmsF32x4 w =
            weight_aligned ? detail::rms_load_bf16_x4(weight_ptr + base)
                           : load_bf16_x4_scalar(weight_ptr + base, 4u);

        alignas(8) detail::bf16 nb[4];
        nb[0] = __float2bfloat16((x.x0 * inv) * (1.0f + w.x0));
        nb[1] = __float2bfloat16((x.x1 * inv) * (1.0f + w.x1));
        nb[2] = __float2bfloat16((x.x2 * inv) * (1.0f + w.x2));
        nb[3] = __float2bfloat16((x.x3 * inv) * (1.0f + w.x3));
        if (norm_aligned) {
            *reinterpret_cast<uint64_t*>(norm_ptr + base) =
                *reinterpret_cast<const uint64_t*>(nb);
        } else {
            norm_ptr[base + 0u] = nb[0];
            norm_ptr[base + 1u] = nb[1];
            norm_ptr[base + 2u] = nb[2];
            norm_ptr[base + 3u] = nb[3];
        }
        const float q0 = __bfloat162float(nb[0]);
        const float q1 = __bfloat162float(nb[1]);
        const float q2 = __bfloat162float(nb[2]);
        const float q3 = __bfloat162float(nb[3]);
        const float v0 = isfinite(q0) ? q0 : 0.0f;
        const float v1 = isfinite(q1) ? q1 : 0.0f;
        const float v2 = isfinite(q2) ? q2 : 0.0f;
        const float v3 = isfinite(q3) ? q3 : 0.0f;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor(amax, 1u, 8u));
        amax = fmaxf(amax, __shfl_xor(amax, 2u, 8u));
        amax = fmaxf(amax, __shfl_xor(amax, 4u, 8u));
        const float scale = amax > 0.0f ? fmaxf(amax * (1.0f / 127.0f), 0x1p-126f) : 1.0f;
        const float inv_s = amax >= 127.0f * 0x1p-126f ? __fdividef(127.0f, amax) : 1.0f / scale;
        *reinterpret_cast<uint32_t*>(qcode_ptr + base) =
            hc_pack_i8x4(v0, v1, v2, v3, inv_s);
        if ((tid & 7u) == 0u) qscale_ptr[base >> 5u] = scale;
    }
}

template <class Work>
__device__ __forceinline__ void hc_run_phase(
    uint32_t tasks, uint32_t* next, uint32_t* done, uint32_t& ticket, Work work) {
    for (;;) {
        if (threadIdx.x == 0u) {
            ticket = __scoped_atomic_fetch_add(next, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        __syncthreads();
        const uint32_t task = ticket;
        __syncthreads();
        if (task >= tasks) break;
        work(task);
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (threadIdx.x == 0u) {
            __scoped_atomic_fetch_add(done, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        }
    }
    if (threadIdx.x == 0u) {
        while (__scoped_atomic_load_n(done, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) != tasks) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

constexpr uint32_t kHcReadFusedThreads = 256u;
constexpr uint32_t kHcReadFusedActSmemElems = 8192u;

template <uint32_t kRows, bool kExact>
__device__ __forceinline__ void hyper_read_fused_int8_w32_body(
    HyperReadFusedArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint32_t grid_blocks = gridDim.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t width = 4u * args.hidden;
    const uint32_t rows = kExact ? kRows : args.rows;

    __shared__ uint32_t ticket;
    __shared__ float s_wave_sums[8];
    union alignas(16) HcFusedSmem {
        float red[8u * kRows];
        uint16_t act[kHcReadFusedActSmemElems];
    };
    __shared__ HcFusedSmem smem;

    if (args.raw_input != nullptr) {
        const uint32_t total_groups = rows * 4u;
        hc_run_phase(total_groups, &args.work->norm_next, &args.work->norm_done, ticket, [&](uint32_t work) {
            const uint32_t row = work >> 2u;
            const uint32_t h = work & 3u;
            const uint32_t g0 = h * args.hidden;
            const detail::bf16* in_ptr =
                reinterpret_cast<const detail::bf16*>(args.raw_input) +
                static_cast<size_t>(row) * args.raw_stride + g0;
            detail::bf16* norm_ptr =
                reinterpret_cast<detail::bf16*>(args.normed) +
                static_cast<size_t>(row) * args.normed_stride + g0;
            const detail::bf16* weight_ptr =
                reinterpret_cast<const detail::bf16*>(args.norm_weight) + g0;

            detail::RmsF32x4 c0{};
            detail::RmsF32x4 c1{};
            detail::RmsF32x4 c2{};
            detail::RmsF32x4 c3{};
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            uint32_t chunk = 0u;
            for (size_t base = tid * 4u; base < args.hidden;
                 base += kHcReadFusedThreads * 4u, ++chunk) {
                const detail::RmsF32x4 x = detail::rms_load_bf16_x4(in_ptr + base);
                if (chunk == 0u) c0 = x;
                else if (chunk == 1u) c1 = x;
                else if (chunk == 2u) c2 = x;
                else if (chunk == 3u) c3 = x;
                detail::rms_accumulate_squares(x, sum0, sum1);
            }
            const float inv = detail::rms_block_inverse_safe(
                sum0 + sum1, s_wave_sums, args.hidden, args.eps,
                [&](size_t base, uint32_t) -> detail::RmsF32x4 {
                    return detail::rms_load_bf16_x4(in_ptr + base);
                });
            chunk = 0u;
            for (size_t base = tid * 4u; base < args.hidden;
                 base += kHcReadFusedThreads * 4u, ++chunk) {
                detail::RmsF32x4 x;
                if (chunk == 0u) x = c0;
                else if (chunk == 1u) x = c1;
                else if (chunk == 2u) x = c2;
                else if (chunk == 3u) x = c3;
                else x = detail::rms_load_bf16_x4(in_ptr + base);
                const detail::RmsF32x4 w = detail::rms_load_bf16_x4(weight_ptr + base);
                detail::RmsF32x4 outv;
                outv.x0 = (x.x0 * inv) * (1.0f + w.x0);
                outv.x1 = (x.x1 * inv) * (1.0f + w.x1);
                outv.x2 = (x.x2 * inv) * (1.0f + w.x2);
                outv.x3 = (x.x3 * inv) * (1.0f + w.x3);
                detail::rms_store_bf16_x4(norm_ptr + base, outv);
            }
        });
    }

    hc_run_phase(grid_blocks, &args.work->projection_next, &args.work->projection_done, ticket, [&](uint32_t part) {
        const shelf::bf16_t* normed_base = static_cast<const shelf::bf16_t*>(args.normed);
        const uint8_t* down_codes = static_cast<const uint8_t*>(args.down_codes);
        const __half* down_scales = static_cast<const __half*>(args.down_scales);
        shelf::bf16_t* down_act_base = static_cast<shelf::bf16_t*>(args.down_act);
        const uint32_t k_groups = width >> 5u;
        const uint32_t grp_id = tid >> 1u;
        const uint32_t half_in_grp = tid & 1u;

        constexpr uint32_t kProjTile = kRows <= 8u ? kRows : 8u;
        const uint32_t row_end = kRows <= 8u ? 1u : rows;
#pragma clang loop unroll(disable)
        for (uint32_t first = 0u; first < row_end; first += kProjTile) {
            const uint32_t tile_rows = min(kProjTile, rows - first);
            for (uint32_t out_row = part; out_row < args.lowrank; out_row += grid_blocks) {
                const uint8_t* code_row = down_codes + static_cast<uint64_t>(out_row) * width;
                const __half* scale_row = down_scales + static_cast<uint64_t>(out_row) * k_groups;
                float acc[kProjTile];
#pragma unroll
                for (uint32_t r = 0u; r < kProjTile; ++r) acc[r] = 0.0f;

                for (uint32_t g = grp_id; g < k_groups; g += 128u) {
                    const uint32_t k_off = (g << 5u) + (half_in_grp << 4u);
                    const uint4 wv = *reinterpret_cast<const uint4*>(code_row + k_off);
                    uint32_t wb0[4];
                    uint32_t wb1[4];
                    hc_unpack_i8x8_to_bf16x2(make_uint2(wv.x, wv.y), wb0);
                    hc_unpack_i8x8_to_bf16x2(make_uint2(wv.z, wv.w), wb1);
                    const float scale = __half2float(scale_row[g]);
#pragma unroll
                    for (uint32_t r = 0u; r < kProjTile; ++r) {
                        if (kExact || r < tile_rows) {
                            const shelf::bf16_t* hp =
                                normed_base + static_cast<uint64_t>(first + r) * args.normed_stride + k_off;
                            const uint4 x0 = *reinterpret_cast<const uint4*>(hp);
                            const uint4 x1 = *reinterpret_cast<const uint4*>(hp + 8u);
                            float dot = hc_dot8_bf16x2(wb0, x0);
                            dot = hc_accumulate_bf16_pair(wb1[0], x1.x, dot);
                            dot = hc_accumulate_bf16_pair(wb1[1], x1.y, dot);
                            dot = hc_accumulate_bf16_pair(wb1[2], x1.z, dot);
                            dot = hc_accumulate_bf16_pair(wb1[3], x1.w, dot);
                            acc[r] = __fmaf_rn(dot, scale, acc[r]);
                        }
                    }
                }

#pragma unroll
                for (uint32_t r = 0u; r < kProjTile; ++r) {
                    if (kExact || r < tile_rows) {
                        const float ws = hc_warp_sum(acc[r]);
                        if (lane == 0u) smem.red[wave * kProjTile + r] = ws;
                    }
                }
                __syncthreads();
                if (tid < kProjTile && (kExact || tid < tile_rows)) {
                    float sum = 0.0f;
#pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) sum += smem.red[w * kProjTile + tid];
                    const float d = bf16_round_f32(sum);
                    const float xs = d * args.silu_scale;
                    const float act = __fdividef(xs, 1.0f + __expf(-xs));
                    down_act_base[static_cast<uint64_t>(first + tid) * args.down_act_stride + out_row] =
                        bf16_store(act);
                }
                __syncthreads();
            }

            if (args.inject_weight != nullptr && part < 4u) {
                const shelf::bf16_t* inj_w =
                    static_cast<const shelf::bf16_t*>(args.inject_weight) +
                    static_cast<uint64_t>(part) * width;
                shelf::bf16_t* inj_out = static_cast<shelf::bf16_t*>(args.injection);
                float acc[kProjTile];
#pragma unroll
                for (uint32_t r = 0u; r < kProjTile; ++r) acc[r] = 0.0f;
                const uint32_t chunks8 = width >> 3u;
                for (uint32_t c = tid; c < chunks8; c += kHcReadFusedThreads) {
                    const uint32_t k_off = c << 3u;
                    const uint4 wv = *reinterpret_cast<const uint4*>(inj_w + k_off);
                    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                    for (uint32_t r = 0u; r < kProjTile; ++r) {
                        if (kExact || r < tile_rows) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(
                                normed_base + static_cast<uint64_t>(first + r) * args.normed_stride + k_off);
                            const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                            for (uint32_t p = 0u; p < 4u; ++p) {
                                acc[r] = __fmaf_rn(
                                    __uint_as_float((ww[p] & 0xFFFFu) << 16u),
                                    __uint_as_float((xw[p] & 0xFFFFu) << 16u), acc[r]);
                                acc[r] = __fmaf_rn(
                                    __uint_as_float(ww[p] & 0xFFFF0000u),
                                    __uint_as_float(xw[p] & 0xFFFF0000u), acc[r]);
                            }
                        }
                    }
                }
#pragma unroll
                for (uint32_t r = 0u; r < kProjTile; ++r) {
                    if (kExact || r < tile_rows) {
                        const float ws = hc_warp_sum(acc[r]);
                        if (lane == 0u) smem.red[wave * kProjTile + r] = ws;
                    }
                }
                __syncthreads();
                if (tid < kProjTile && (kExact || tid < tile_rows)) {
                    float sum = 0.0f;
#pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) sum += smem.red[w * kProjTile + tid];
                    const float d = bf16_round_f32(sum);
                    const float x = d * args.inject_inv_hc;
                    inj_out[static_cast<uint64_t>(first + tid) * args.injection_stride + part] =
                        bf16_store(__fdividef(args.inject_scale, 1.0f + __expf(-x)));
                }
                __syncthreads();
            }
        }
    });

    {
        const shelf::bf16_t* down_act_base = static_cast<const shelf::bf16_t*>(args.down_act);
        const bool use_smem_act = args.lowrank <= kHcReadFusedActSmemElems / rows;
        if (use_smem_act) {
            const uint32_t chunks8_row = args.lowrank >> 3u;
            const uint32_t total_chunks8 = rows * chunks8_row;
            for (uint32_t idx = tid; idx < total_chunks8; idx += kHcReadFusedThreads) {
                const uint32_t r = idx / chunks8_row;
                const uint32_t c8 = (idx - r * chunks8_row) << 3u;
                *reinterpret_cast<uint4*>(smem.act + r * args.lowrank + c8) =
                    *reinterpret_cast<const uint4*>(
                        down_act_base + static_cast<uint64_t>(r) * args.down_act_stride + c8);
            }
            __syncthreads();
        }

        const uint8_t* up_codes = static_cast<const uint8_t*>(args.up_codes);
        const __half* up_scales = static_cast<const __half*>(args.up_scales);
        const shelf::bf16_t* normed_base = static_cast<const shelf::bf16_t*>(args.normed);
        shelf::bf16_t* out_base = static_cast<shelf::bf16_t*>(args.output);
        const uint32_t up_groups = args.lowrank >> 5u;
        const uint32_t lane4 = lane & 3u;
        const uint32_t grp_in_wave = lane >> 2u;
        const uint32_t total_warps = grid_blocks * 8u;
        constexpr uint32_t kUpTile = (kRows <= 8u) ? kRows : 8u;

        for (uint32_t i = bid * 8u + wave; i < args.hidden; i += total_warps) {
            for (uint32_t r0 = 0u; r0 < rows; r0 += kUpTile) {
                const uint32_t r_cnt = (kExact && kRows <= 8u) ? kUpTile : min(kUpTile, rows - r0);
                float gate_sum[kUpTile][4];
#pragma unroll
                for (uint32_t r = 0u; r < kUpTile; ++r) {
#pragma unroll
                    for (uint32_t h = 0u; h < 4u; ++h) gate_sum[r][h] = 0.0f;
                }

                for (uint32_t g = grp_in_wave; g < up_groups; g += 8u) {
                    const uint32_t k_off = (g << 5u) + (lane4 << 3u);
                    uint32_t wb[4][4];
                    float ws[4];
#pragma unroll
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const uint64_t row_idx = static_cast<uint64_t>(h) * args.hidden + i;
                        const uint2 wv = *reinterpret_cast<const uint2*>(
                            up_codes + row_idx * args.lowrank + k_off);
                        hc_unpack_i8x8_to_bf16x2(wv, wb[h]);
                        ws[h] = __half2float(up_scales[row_idx * up_groups + g]);
                    }
#pragma unroll
                    for (uint32_t r = 0u; r < kUpTile; ++r) {
                        if ((kExact && kRows <= 8u) || r < r_cnt) {
                            const uint4 xv =
                                use_smem_act
                                    ? *reinterpret_cast<const uint4*>(
                                          smem.act + (r0 + r) * args.lowrank + k_off)
                                    : *reinterpret_cast<const uint4*>(
                                          down_act_base +
                                          static_cast<uint64_t>(r0 + r) * args.down_act_stride + k_off);
#pragma unroll
                            for (uint32_t h = 0u; h < 4u; ++h) {
                                gate_sum[r][h] =
                                    __fmaf_rn(hc_dot8_bf16x2(wb[h], xv), ws[h], gate_sum[r][h]);
                            }
                        }
                    }
                }

#pragma unroll
                for (uint32_t r = 0u; r < kUpTile; ++r) {
                    if ((kExact && kRows <= 8u) || r < r_cnt) {
#pragma unroll
                        for (uint32_t h = 0u; h < 4u; ++h) {
                            gate_sum[r][h] = hc_warp_sum(gate_sum[r][h]);
                        }
                    }
                }

                if (lane == 0u) {
#pragma unroll
                    for (uint32_t r = 0u; r < kUpTile; ++r) {
                        if ((kExact && kRows <= 8u) || r < r_cnt) {
                            const uint32_t row = r0 + r;
                            const shelf::bf16_t* normed =
                                normed_base + static_cast<uint64_t>(row) * args.normed_stride;
                            float total = 0.0f;
#pragma unroll
                            for (uint32_t h = 0u; h < 4u; ++h) {
                                const float gv = bf16_round_f32(gate_sum[r][h]);
                                const float gate =
                                    (args.sigmoid_gate != 0u) ? __fdividef(1.0f, 1.0f + __expf(-gv)) : gv;
                                total = __fmaf_rn(gate, bf16_load(normed + h * args.hidden + i), total);
                            }
                            out_base[static_cast<uint64_t>(row) * args.output_stride + i] =
                                bf16_store(total * 0.25f);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0u && __scoped_atomic_fetch_add(&args.work->retired, 1u, __ATOMIC_ACQ_REL,
                                               __MEMORY_SCOPE_DEVICE) + 1u == grid_blocks) {
        *args.work = {};
    }
}

template <uint32_t kRows, bool kExact>
__global__ __launch_bounds__(kHcReadFusedThreads, 2) void hyper_read_fused_int8_w32_kernel(
    HyperReadFusedArgs args) {
    hyper_read_fused_int8_w32_body<kRows, kExact>(args);
}

#if defined(SHELF_GPU_MCU_HSACO)
extern "C" __global__ __launch_bounds__(kHcReadFusedThreads, 2)
void shelf_gpu_mcu_hyper_read_fused_int8_w32_r1(const HyperReadFusedArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    hyper_read_fused_int8_w32_body<1u, true>(*args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256u)
void shelf_gpu_mcu_hyper_apply_rmsnorm_256(const HyperApplyRmsNormArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    hyper_apply_rmsnorm_body<256u, false>(*args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}
#endif

#if defined(__gfx1200__) || defined(__gfx1201__)
__device__ __forceinline__ short8_t hc_unpack_i8x8_to_short8(uint2 wv) {
    uint32_t wb[4];
    hc_unpack_i8x8_to_bf16x2(wv, wb);
    return __builtin_bit_cast(short8_t, make_uint4(wb[0], wb[1], wb[2], wb[3]));
}

__device__ __forceinline__ void hc_grid_barrier(uint32_t* counter, uint32_t target) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0u) {
        __scoped_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        while (__scoped_atomic_load_n(counter, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < target) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

__device__ __forceinline__ void hc_reduce_splitk2_silu_to_lds_device(
    const shelf::bf16_t* __restrict__ partial_bf16_base,
    uint32_t partial_bf16_stride,
    shelf::bf16_t* __restrict__ down_act_base,
    uint32_t down_act_stride,
    uint16_t* __restrict__ s_act,
    uint32_t act_pitch,
    uint32_t rows,
    uint32_t lowrank,
    float silu_scale,
    bool write_global_down_act) {
    const uint32_t tid = threadIdx.x;
    const uint32_t total = 16u * lowrank;
    for (uint32_t idx = tid; idx < total; idx += kHcReadFusedThreads) {
        const uint32_t r = idx / lowrank;
        const uint32_t n = idx - r * lowrank;
        uint16_t bv = 0u;
        if (r < rows) {
            const float* prow = reinterpret_cast<const float*>(
                partial_bf16_base + static_cast<uint64_t>(r) * partial_bf16_stride);
            const float sum = prow[n] + prow[lowrank + n];
            const float d = bf16_round_f32(sum);
            const float xs = d * silu_scale;
            const float act = __fdividef(xs, 1.0f + __expf(-xs));
            const shelf::bf16_t stored = bf16_store(act);
            bv = stored.data;
            if (write_global_down_act && down_act_base != nullptr) {
                down_act_base[static_cast<uint64_t>(r) * down_act_stride + n] = stored;
            }
        }
        s_act[r * act_pitch + n] = bv;
    }
    __syncthreads();
}

[[maybe_unused]] __device__ __forceinline__ void hc_down_silu_lds_row_device(
    const shelf::bf16_t* __restrict__ normed_row,
    const uint8_t* __restrict__ down_codes,
    const __half* __restrict__ down_scales,
    uint16_t* __restrict__ s_hc_low,
    float* __restrict__ s_wave_red,
    uint32_t width,
    uint32_t lowrank,
    float silu_scale) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t k_groups = width >> 5u;
    const uint32_t grp_id = tid >> 1u;
    const uint32_t half_in_grp = tid & 1u;
    for (uint32_t out_row = 0u; out_row < lowrank; ++out_row) {
        const uint8_t* code_row = down_codes + static_cast<uint64_t>(out_row) * width;
        const __half* scale_row = down_scales + static_cast<uint64_t>(out_row) * k_groups;
        float acc = 0.0f;
        for (uint32_t g = grp_id; g < k_groups; g += 128u) {
            const uint32_t k_off = (g << 5u) + (half_in_grp << 4u);
            const uint4 wv = *reinterpret_cast<const uint4*>(code_row + k_off);
            uint32_t wb0[4];
            uint32_t wb1[4];
            hc_unpack_i8x8_to_bf16x2(make_uint2(wv.x, wv.y), wb0);
            hc_unpack_i8x8_to_bf16x2(make_uint2(wv.z, wv.w), wb1);
            const float scale = __half2float(scale_row[g]);
            const uint4 x0 = *reinterpret_cast<const uint4*>(normed_row + k_off);
            const uint4 x1 = *reinterpret_cast<const uint4*>(normed_row + k_off + 8u);
            float dot = hc_dot8_bf16x2(wb0, x0);
            dot = hc_accumulate_bf16_pair(wb1[0], x1.x, dot);
            dot = hc_accumulate_bf16_pair(wb1[1], x1.y, dot);
            dot = hc_accumulate_bf16_pair(wb1[2], x1.z, dot);
            dot = hc_accumulate_bf16_pair(wb1[3], x1.w, dot);
            acc = __fmaf_rn(dot, scale, acc);
        }
        const float ws = hc_warp_sum(acc);
        if (lane == 0u) s_wave_red[wave] = ws;
        __syncthreads();
        if (tid == 0u) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s_wave_red[w];
            const float d = bf16_round_f32(sum);
            const float xs = d * silu_scale;
            const float act = __fdividef(xs, 1.0f + __expf(-xs));
            s_hc_low[out_row] = bf16_store(act).data;
        }
        __syncthreads();
    }
}

[[maybe_unused]] __device__ __forceinline__ void hc_up_mix_lds_row_device(
    const uint16_t* __restrict__ s_hc_low,
    const uint8_t* __restrict__ up_codes,
    const __half* __restrict__ up_scales,
    const shelf::bf16_t* __restrict__ normed_row,
    shelf::bf16_t* __restrict__ out_row,
    uint32_t hidden,
    uint32_t lowrank,
    uint32_t sigmoid_gate) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t up_groups = lowrank >> 5u;
    const uint32_t lane4 = lane & 3u;
    const uint32_t grp_in_wave = lane >> 2u;
    for (uint32_t i = wave; i < hidden; i += 8u) {
        float gate_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t g = grp_in_wave; g < up_groups; g += 8u) {
            const uint32_t k_off = (g << 5u) + (lane4 << 3u);
            const uint4 xv = *reinterpret_cast<const uint4*>(s_hc_low + k_off);
#pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                const uint64_t row_idx = static_cast<uint64_t>(h) * hidden + i;
                const uint2 wv = *reinterpret_cast<const uint2*>(
                    up_codes + row_idx * lowrank + k_off);
                const float ws = __half2float(up_scales[row_idx * up_groups + g]);
                gate_sum[h] = __fmaf_rn(hc_dot8_i8_bf16(wv, xv), ws, gate_sum[h]);
            }
        }
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) gate_sum[h] = hc_warp_sum(gate_sum[h]);
        if (lane == 0u) {
            float total = 0.0f;
#pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                const float gv = bf16_round_f32(gate_sum[h]);
                const float gate = (sigmoid_gate != 0u) ? __fdividef(1.0f, 1.0f + __expf(-gv)) : gv;
                total = __fmaf_rn(gate, bf16_load(normed_row + h * hidden + i), total);
            }
            out_row[i] = bf16_store(total * 0.25f);
        }
    }
}

#endif

__global__ __launch_bounds__(kHcReadFusedThreads, 2) void hyper_up_mix_bf16_small_wmma_kernel(
    HyperUpMixArgs args) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr uint32_t kP2WPitch = 72u;
    constexpr uint32_t kP2ActTilePitch = 72u;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t khalf = lane >> 4u;
    const uint32_t r0 = blockIdx.y * 16u;
    const uint32_t i0 = blockIdx.x * 16u;
    if (r0 >= args.rows || i0 >= args.hidden) return;
    const uint32_t tile_rows = min(16u, args.rows - r0);

    struct alignas(16) HcBf16SmallSmem {
        uint16_t sAct[kHcReadFusedActSmemElems];
        union {
            uint16_t sW[64u * kP2WPitch];
            float red[4u * 16u * 16u];
        } u;
    };
    static_assert(sizeof(HcBf16SmallSmem) <= 32u * 1024u);
    __shared__ HcBf16SmallSmem smem;

    const shelf::bf16_t* input_base = static_cast<const shelf::bf16_t*>(args.input);
    const shelf::bf16_t* up_base = static_cast<const shelf::bf16_t*>(args.up_weight);
    const shelf::bf16_t* normed_base = static_cast<const shelf::bf16_t*>(args.normed);
    shelf::bf16_t* out_base = static_cast<shelf::bf16_t*>(args.output);

    const uint32_t act_pitch = args.k + 8u;
    const bool act_in_smem = act_pitch <= kHcReadFusedActSmemElems / 16u;
    if (act_in_smem) {
        const uint32_t chunks8_row = args.k >> 3u;
        const uint32_t total_chunks8 = 16u * chunks8_row;
        for (uint32_t idx = tid; idx < total_chunks8; idx += kHcReadFusedThreads) {
            const uint32_t r = idx / chunks8_row;
            const uint32_t c8 = (idx - r * chunks8_row) << 3u;
            *reinterpret_cast<uint4*>(smem.sAct + r * act_pitch + c8) =
                (r < tile_rows)
                    ? *reinterpret_cast<const uint4*>(
                          input_base + static_cast<uint64_t>(r0 + r) * args.input_stride + c8)
                    : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
    }

    const uint32_t hc_wave = wave & 3u;
    const uint32_t kh_wave = wave >> 2u;
    const uint32_t wr0 = tid >> 3u;
    const uint32_t wr1 = wr0 + 32u;
    const uint32_t wk = (tid & 7u) << 3u;
    const uint32_t ar = tid >> 3u;
    const uint32_t ak = (tid & 7u) << 3u;
    const uint32_t a_pitch = act_in_smem ? act_pitch : kP2ActTilePitch;
    const uint32_t w_row = (hc_wave << 4u) + lane16;
    const uint32_t e0 = khalf << 3u;
    const uint64_t up_row0 = static_cast<uint64_t>(wr0 >> 4u) * args.hidden + i0 + (wr0 & 15u);
    const uint64_t up_row1 = static_cast<uint64_t>(wr1 >> 4u) * args.hidden + i0 + (wr1 & 15u);

    uint4 pw0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pw1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pa = make_uint4(0u, 0u, 0u, 0u);

    auto fetch_tile = [&](uint32_t k0) {
        const uint32_t kw = k0 + wk;
        const bool kw_ok = kw < args.k;
        pw0 = kw_ok ? *reinterpret_cast<const uint4*>(up_base + up_row0 * args.k + kw)
                    : make_uint4(0u, 0u, 0u, 0u);
        pw1 = kw_ok ? *reinterpret_cast<const uint4*>(up_base + up_row1 * args.k + kw)
                    : make_uint4(0u, 0u, 0u, 0u);
        if (!act_in_smem && tid < 128u) {
            const uint32_t ka = k0 + ak;
            pa = (ka < args.k && ar < tile_rows)
                     ? *reinterpret_cast<const uint4*>(
                           input_base + static_cast<uint64_t>(r0 + ar) * args.input_stride + ka)
                     : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    float8_t acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    fetch_tile(0u);
    for (uint32_t k0 = 0u; k0 < args.k; k0 += 64u) {
        if (k0 > 0u) __syncthreads();
        *reinterpret_cast<uint4*>(smem.u.sW + wr0 * kP2WPitch + wk) = pw0;
        *reinterpret_cast<uint4*>(smem.u.sW + wr1 * kP2WPitch + wk) = pw1;
        if (!act_in_smem && tid < 128u) {
            *reinterpret_cast<uint4*>(smem.sAct + ar * kP2ActTilePitch + ak) = pa;
        }
        __syncthreads();
        if (k0 + 64u < args.k) fetch_tile(k0 + 64u);

        if (k0 + (kh_wave << 5u) < args.k) {
            const uint32_t k_a0 = (act_in_smem ? k0 : 0u) + (kh_wave << 5u) + (khalf << 3u);
            const uint32_t k_w0 = (kh_wave << 5u) + (khalf << 3u);
            const short8_t af0 = __builtin_bit_cast(
                short8_t, *reinterpret_cast<const uint4*>(smem.sAct + lane16 * a_pitch + k_a0));
            const short8_t af1 = __builtin_bit_cast(
                short8_t, *reinterpret_cast<const uint4*>(smem.sAct + lane16 * a_pitch + k_a0 + 16u));
            const short8_t bf0 = __builtin_bit_cast(
                short8_t, *reinterpret_cast<const uint4*>(smem.u.sW + w_row * kP2WPitch + k_w0));
            const short8_t bf1 = __builtin_bit_cast(
                short8_t, *reinterpret_cast<const uint4*>(smem.u.sW + w_row * kP2WPitch + k_w0 + 16u));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af0, bf0, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af1, bf1, acc);
        }
    }

    __syncthreads();
    if (kh_wave == 1u) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            smem.u.red[(hc_wave * 16u + e0 + e) * 16u + lane16] = acc[e];
        }
    }
    __syncthreads();
    if (kh_wave == 0u) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = e0 + e;
            if (r < tile_rows) {
                const float sum = acc[e] + smem.u.red[(hc_wave * 16u + r) * 16u + lane16];
                const float gv = bf16_round_f32(sum);
                const float gate =
                    (args.sigmoid_gate != 0u) ? __fdividef(1.0f, 1.0f + __expf(-gv)) : gv;
                const float nv = bf16_load(
                    normed_base + static_cast<uint64_t>(r0 + r) * args.normed_stride +
                    static_cast<uint64_t>(hc_wave) * args.hidden + i0 + lane16);
                smem.u.red[(hc_wave * 16u + r) * 16u + lane16] = gate * nv;
            }
        }
    }
    __syncthreads();
    const uint32_t out_r = tid >> 4u;
    const uint32_t out_c = tid & 15u;
    if (out_r < tile_rows) {
        const float total =
            smem.u.red[(0u * 16u + out_r) * 16u + out_c] +
            smem.u.red[(1u * 16u + out_r) * 16u + out_c] +
            smem.u.red[(2u * 16u + out_r) * 16u + out_c] +
            smem.u.red[(3u * 16u + out_r) * 16u + out_c];
        out_base[static_cast<uint64_t>(r0 + out_r) * args.output_stride + i0 + out_c] =
            bf16_store(total * 0.25f);
    }
#else
    (void)args;
#endif
}

__global__ __launch_bounds__(kHcReadFusedThreads, 2) void hyper_read_fused_int8_w32_wmma_kernel(
    HyperReadFusedArgs args) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr uint32_t kP1APitch = 264u;
    constexpr uint32_t kP1WPitch = 272u;
    constexpr uint32_t kP2WPitch = 72u;
    constexpr uint32_t kP2ActTilePitch = 72u;

    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint32_t grid_blocks = gridDim.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t khalf = lane >> 4u;
    const uint32_t width = 4u * args.hidden;
    const uint32_t rows = args.rows;

    __shared__ uint32_t ticket;
    __shared__ float s_wave_sums[8];
    union alignas(16) HcWmmaSmem {
        struct {
            uint16_t sA[16u * kP1APitch];
            uint8_t sW[16u * kP1WPitch];
            float sS[16u * 8u];
        } p1;
        struct {
            float red[8u * 16u * 16u];
            float inj_red[8u * 8u];
        } p1_red;
        struct {
            uint16_t sAct[kHcReadFusedActSmemElems];
            union {
                struct {
                    uint8_t sW[64u * kP2WPitch];
                    float sS[64u * 2u];
                } gemm;
                float red[4u * 16u * 16u];
            } u;
        } p2;
    };
    static_assert(sizeof(HcWmmaSmem) <= 32u * 1024u);
    __shared__ HcWmmaSmem smem;

    const uint32_t act_pitch = args.lowrank + 8u;
    const bool act_in_smem = act_pitch <= kHcReadFusedActSmemElems / 16u;
    const bool splitk2_ok =
        act_in_smem &&
        rows <= 8u &&
        (width & 511u) == 0u &&
        (args.lowrank & 15u) == 0u &&
        ((args.lowrank >> 3u) + 4u) <= grid_blocks &&
        static_cast<uint64_t>(args.lowrank) * 4ull <= static_cast<uint64_t>(args.hidden) &&
        (args.output_stride & 1u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.output) & 3u) == 0u;

    if (splitk2_ok) {
        if (args.raw_input != nullptr) {
            const uint32_t total_groups = rows * 4u;
            for (uint32_t work = bid; work < total_groups; work += grid_blocks) {
                const uint32_t row = work >> 2u;
                const uint32_t h = work & 3u;
                const uint32_t g0 = h * args.hidden;
                const detail::bf16* in_ptr =
                    reinterpret_cast<const detail::bf16*>(args.raw_input) +
                    static_cast<size_t>(row) * args.raw_stride + g0;
                detail::bf16* norm_ptr =
                    reinterpret_cast<detail::bf16*>(args.normed) +
                    static_cast<size_t>(row) * args.normed_stride + g0;
                const detail::bf16* weight_ptr =
                    reinterpret_cast<const detail::bf16*>(args.norm_weight) + g0;

                detail::RmsF32x4 c0{};
                detail::RmsF32x4 c1{};
                detail::RmsF32x4 c2{};
                detail::RmsF32x4 c3{};
                float sum0 = 0.0f;
                float sum1 = 0.0f;
                uint32_t chunk = 0u;
                for (size_t base = tid * 4u; base < args.hidden;
                     base += kHcReadFusedThreads * 4u, ++chunk) {
                    const detail::RmsF32x4 x = detail::rms_load_bf16_x4(in_ptr + base);
                    if (chunk == 0u) c0 = x;
                    else if (chunk == 1u) c1 = x;
                    else if (chunk == 2u) c2 = x;
                    else if (chunk == 3u) c3 = x;
                    detail::rms_accumulate_squares(x, sum0, sum1);
                }
                const float inv = detail::rms_block_inverse_safe(
                    sum0 + sum1, s_wave_sums, args.hidden, args.eps,
                    [&](size_t base, uint32_t) -> detail::RmsF32x4 {
                        return detail::rms_load_bf16_x4(in_ptr + base);
                    });
                chunk = 0u;
                for (size_t base = tid * 4u; base < args.hidden;
                     base += kHcReadFusedThreads * 4u, ++chunk) {
                    detail::RmsF32x4 x;
                    if (chunk == 0u) x = c0;
                    else if (chunk == 1u) x = c1;
                    else if (chunk == 2u) x = c2;
                    else if (chunk == 3u) x = c3;
                    else x = detail::rms_load_bf16_x4(in_ptr + base);
                    const detail::RmsF32x4 w = detail::rms_load_bf16_x4(weight_ptr + base);
                    detail::RmsF32x4 outv;
                    outv.x0 = (x.x0 * inv) * (1.0f + w.x0);
                    outv.x1 = (x.x1 * inv) * (1.0f + w.x1);
                    outv.x2 = (x.x2 * inv) * (1.0f + w.x2);
                    outv.x3 = (x.x3 * inv) * (1.0f + w.x3);
                    detail::rms_store_bf16_x4(norm_ptr + base, outv);
                }
            }
            hc_grid_barrier(&args.work->norm_done, grid_blocks);
        }

        const shelf::bf16_t* normed_base = static_cast<const shelf::bf16_t*>(args.normed);
        const uint8_t* down_codes = static_cast<const uint8_t*>(args.down_codes);
        const uint16_t* down_scales_u16 = static_cast<const uint16_t*>(args.down_scales);
        shelf::bf16_t* out_base = static_cast<shelf::bf16_t*>(args.output);
        const uint32_t k_groups = width >> 5u;
        const uint32_t chunk_w = width >> 1u;
        const uint32_t n_tiles = args.lowrank >> 4u;
        const uint32_t total_p1 = n_tiles << 1u;

        const uint32_t ar = tid >> 5u;
        const uint32_t ak = (tid & 31u) << 3u;
        const uint32_t wr = tid >> 4u;
        const uint32_t wk = (tid & 15u) << 4u;
        const uint32_t sr = tid >> 3u;
        const uint32_t sg = tid & 7u;

        if (bid < total_p1) {
            const uint32_t n0 = (bid >> 1u) << 4u;
            const uint32_t ks = bid & 1u;
            const uint32_t k_begin = ks * chunk_w;
            const uint32_t k_end = k_begin + chunk_w;

            uint4 pa0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 pa1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 pw = make_uint4(0u, 0u, 0u, 0u);
            uint16_t ps = 0u;

            auto fetch_sk = [&](uint32_t k0) {
                const uint32_t ka = k0 + ak;
                pa0 = (ar < rows)
                          ? *reinterpret_cast<const uint4*>(
                                normed_base + static_cast<uint64_t>(ar) * args.normed_stride + ka)
                          : make_uint4(0u, 0u, 0u, 0u);
                pa1 = ((ar + 8u) < rows)
                          ? *reinterpret_cast<const uint4*>(
                                normed_base + static_cast<uint64_t>(ar + 8u) * args.normed_stride + ka)
                          : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t kw = k0 + wk;
                pw = *reinterpret_cast<const uint4*>(
                    down_codes + static_cast<uint64_t>(n0 + wr) * width + kw);
                if (tid < 128u) {
                    const uint32_t gg = (k0 >> 5u) + sg;
                    ps = down_scales_u16[static_cast<uint64_t>(n0 + sr) * k_groups + gg];
                }
            };

            float8_t acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            fetch_sk(k_begin);
            for (uint32_t k0 = k_begin; k0 < k_end; k0 += 256u) {
                if (k0 > k_begin) __syncthreads();
                *reinterpret_cast<uint4*>(smem.p1.sA + ar * kP1APitch + ak) = pa0;
                *reinterpret_cast<uint4*>(smem.p1.sA + (ar + 8u) * kP1APitch + ak) = pa1;
                *reinterpret_cast<uint4*>(smem.p1.sW + wr * kP1WPitch + wk) = pw;
                if (tid < 128u) {
                    smem.p1.sS[sr * 8u + sg] = __half2float(__ushort_as_half(ps));
                }
                __syncthreads();
                if (k0 + 256u < k_end) fetch_sk(k0 + 256u);

                const uint32_t k_sub0 = (wave << 5u) + (khalf << 3u);
                const uint32_t k_sub1 = k_sub0 + 16u;
                const short8_t af0 = __builtin_bit_cast(
                    short8_t, *reinterpret_cast<const uint4*>(smem.p1.sA + lane16 * kP1APitch + k_sub0));
                const short8_t af1 = __builtin_bit_cast(
                    short8_t, *reinterpret_cast<const uint4*>(smem.p1.sA + lane16 * kP1APitch + k_sub1));
                const short8_t bf0 = hc_unpack_i8x8_to_short8(
                    *reinterpret_cast<const uint2*>(smem.p1.sW + lane16 * kP1WPitch + k_sub0));
                const short8_t bf1 = hc_unpack_i8x8_to_short8(
                    *reinterpret_cast<const uint2*>(smem.p1.sW + lane16 * kP1WPitch + k_sub1));
                float8_t step = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                step = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af0, bf0, step);
                step = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af1, bf1, step);
                const float ws = smem.p1.sS[lane16 * 8u + wave];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    acc[e] = __fmaf_rn(step[e], ws, acc[e]);
                }
            }
            __syncthreads();
            const uint32_t e0 = khalf << 3u;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                smem.p1_red.red[(wave * 16u + e0 + e) * 16u + lane16] = acc[e];
            }
            __syncthreads();
            const uint32_t r = tid >> 4u;
            const uint32_t c = tid & 15u;
            if (r < rows) {
                float sum = 0.0f;
#pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    sum += smem.p1_red.red[(w * 16u + r) * 16u + c];
                }
                float* prow = reinterpret_cast<float*>(
                    out_base + static_cast<uint64_t>(r) * args.output_stride);
                prow[ks * args.lowrank + n0 + c] = sum;
            }
            __syncthreads();
        } else if (args.inject_weight != nullptr && bid >= total_p1 && bid < total_p1 + 4u) {
            const uint32_t inj_row = bid - total_p1;
            const shelf::bf16_t* inj_w =
                static_cast<const shelf::bf16_t*>(args.inject_weight) +
                static_cast<uint64_t>(inj_row) * width;
            shelf::bf16_t* inj_out = static_cast<shelf::bf16_t*>(args.injection);
            const uint32_t chunks8 = width >> 3u;
#pragma clang loop unroll(disable)
            for (uint32_t first = 0u; first < rows; first += 8u) {
                const uint32_t tile_rows = min(8u, rows - first);
                float acc[8];
#pragma unroll
                for (uint32_t r = 0u; r < 8u; ++r) acc[r] = 0.0f;
                for (uint32_t c = tid; c < chunks8; c += kHcReadFusedThreads) {
                    const uint32_t k_off = c << 3u;
                    const uint4 wv = *reinterpret_cast<const uint4*>(inj_w + k_off);
                    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        if (r < tile_rows) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(
                                normed_base + static_cast<uint64_t>(first + r) * args.normed_stride + k_off);
                            const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                            for (uint32_t p = 0u; p < 4u; ++p) {
                                acc[r] = __fmaf_rn(
                                    __uint_as_float((ww[p] & 0xFFFFu) << 16u),
                                    __uint_as_float((xw[p] & 0xFFFFu) << 16u), acc[r]);
                                acc[r] = __fmaf_rn(
                                    __uint_as_float(ww[p] & 0xFFFF0000u),
                                    __uint_as_float(xw[p] & 0xFFFF0000u), acc[r]);
                            }
                        }
                    }
                }
#pragma unroll
                for (uint32_t r = 0u; r < 8u; ++r) {
                    if (r < tile_rows) {
                        const float ws = hc_warp_sum(acc[r]);
                        if (lane == 0u) smem.p1_red.inj_red[wave * 8u + r] = ws;
                    }
                }
                __syncthreads();
                if (tid < tile_rows) {
                    float sum = 0.0f;
#pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) sum += smem.p1_red.inj_red[w * 8u + tid];
                    const float d = bf16_round_f32(sum);
                    const float x = d * args.inject_inv_hc;
                    inj_out[static_cast<uint64_t>(first + tid) * args.injection_stride + inj_row] =
                        bf16_store(__fdividef(args.inject_scale, 1.0f + __expf(-x)));
                }
                __syncthreads();
            }
        }

        hc_grid_barrier(&args.work->projection_done, grid_blocks);
        hc_reduce_splitk2_silu_to_lds_device(
            out_base, args.output_stride,
            static_cast<shelf::bf16_t*>(args.down_act), args.down_act_stride,
            smem.p2.sAct, act_pitch, rows, args.lowrank, args.silu_scale, bid == 0u);
        hc_grid_barrier(&args.work->projection_next, grid_blocks);
    } else {
        if (args.raw_input != nullptr) {
            const uint32_t total_groups = rows * 4u;
            hc_run_phase(total_groups, &args.work->norm_next, &args.work->norm_done, ticket, [&](uint32_t work) {
                const uint32_t row = work >> 2u;
                const uint32_t h = work & 3u;
                const uint32_t g0 = h * args.hidden;
                const detail::bf16* in_ptr =
                    reinterpret_cast<const detail::bf16*>(args.raw_input) +
                    static_cast<size_t>(row) * args.raw_stride + g0;
                detail::bf16* norm_ptr =
                    reinterpret_cast<detail::bf16*>(args.normed) +
                    static_cast<size_t>(row) * args.normed_stride + g0;
                const detail::bf16* weight_ptr =
                    reinterpret_cast<const detail::bf16*>(args.norm_weight) + g0;

                detail::RmsF32x4 c0{};
                detail::RmsF32x4 c1{};
                detail::RmsF32x4 c2{};
                detail::RmsF32x4 c3{};
                float sum0 = 0.0f;
                float sum1 = 0.0f;
                uint32_t chunk = 0u;
                for (size_t base = tid * 4u; base < args.hidden;
                     base += kHcReadFusedThreads * 4u, ++chunk) {
                    const detail::RmsF32x4 x = detail::rms_load_bf16_x4(in_ptr + base);
                    if (chunk == 0u) c0 = x;
                    else if (chunk == 1u) c1 = x;
                    else if (chunk == 2u) c2 = x;
                    else if (chunk == 3u) c3 = x;
                    detail::rms_accumulate_squares(x, sum0, sum1);
                }
                const float inv = detail::rms_block_inverse_safe(
                    sum0 + sum1, s_wave_sums, args.hidden, args.eps,
                    [&](size_t base, uint32_t) -> detail::RmsF32x4 {
                        return detail::rms_load_bf16_x4(in_ptr + base);
                    });
                chunk = 0u;
                for (size_t base = tid * 4u; base < args.hidden;
                     base += kHcReadFusedThreads * 4u, ++chunk) {
                    detail::RmsF32x4 x;
                    if (chunk == 0u) x = c0;
                    else if (chunk == 1u) x = c1;
                    else if (chunk == 2u) x = c2;
                    else if (chunk == 3u) x = c3;
                    else x = detail::rms_load_bf16_x4(in_ptr + base);
                    const detail::RmsF32x4 w = detail::rms_load_bf16_x4(weight_ptr + base);
                    detail::RmsF32x4 outv;
                    outv.x0 = (x.x0 * inv) * (1.0f + w.x0);
                    outv.x1 = (x.x1 * inv) * (1.0f + w.x1);
                    outv.x2 = (x.x2 * inv) * (1.0f + w.x2);
                    outv.x3 = (x.x3 * inv) * (1.0f + w.x3);
                    detail::rms_store_bf16_x4(norm_ptr + base, outv);
                }
            });
        }

        const uint32_t n_tiles = args.lowrank >> 4u;
        const uint32_t inj_tasks = args.inject_weight != nullptr ? 4u : 0u;
        const uint32_t p1_tasks = n_tiles + inj_tasks;
        hc_run_phase(p1_tasks, &args.work->projection_next, &args.work->projection_done, ticket, [&](uint32_t task) {
            const shelf::bf16_t* normed_base = static_cast<const shelf::bf16_t*>(args.normed);
            if (task < n_tiles) {
                const uint32_t n0 = task << 4u;
                const uint8_t* down_codes = static_cast<const uint8_t*>(args.down_codes);
                const uint16_t* down_scales_u16 = static_cast<const uint16_t*>(args.down_scales);
                shelf::bf16_t* down_act_base = static_cast<shelf::bf16_t*>(args.down_act);
                const uint32_t k_groups = width >> 5u;

                const uint32_t ar = tid >> 5u;
                const uint32_t ak = (tid & 31u) << 3u;
                const uint32_t wr = tid >> 4u;
                const uint32_t wk = (tid & 15u) << 4u;
                const uint32_t sr = tid >> 3u;
                const uint32_t sg = tid & 7u;

                uint4 pa0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 pa1 = make_uint4(0u, 0u, 0u, 0u);
                uint4 pw = make_uint4(0u, 0u, 0u, 0u);
                uint16_t ps = 0u;

                auto fetch = [&](uint32_t k0) {
                    const uint32_t ka = k0 + ak;
                    const bool ka_ok = ka < width;
                    pa0 = (ka_ok && ar < rows)
                              ? *reinterpret_cast<const uint4*>(
                                    normed_base + static_cast<uint64_t>(ar) * args.normed_stride + ka)
                              : make_uint4(0u, 0u, 0u, 0u);
                    pa1 = (ka_ok && (ar + 8u) < rows)
                              ? *reinterpret_cast<const uint4*>(
                                    normed_base + static_cast<uint64_t>(ar + 8u) * args.normed_stride + ka)
                              : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t kw = k0 + wk;
                    pw = (kw < width)
                             ? *reinterpret_cast<const uint4*>(
                                   down_codes + static_cast<uint64_t>(n0 + wr) * width + kw)
                             : make_uint4(0u, 0u, 0u, 0u);
                    if (tid < 128u) {
                        const uint32_t gg = (k0 >> 5u) + sg;
                        ps = (gg < k_groups)
                                 ? down_scales_u16[static_cast<uint64_t>(n0 + sr) * k_groups + gg]
                                 : 0u;
                    }
                };

                float8_t acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                fetch(0u);
                for (uint32_t k0 = 0u; k0 < width; k0 += 256u) {
                    if (k0 > 0u) __syncthreads();
                    *reinterpret_cast<uint4*>(smem.p1.sA + ar * kP1APitch + ak) = pa0;
                    *reinterpret_cast<uint4*>(smem.p1.sA + (ar + 8u) * kP1APitch + ak) = pa1;
                    *reinterpret_cast<uint4*>(smem.p1.sW + wr * kP1WPitch + wk) = pw;
                    if (tid < 128u) {
                        smem.p1.sS[sr * 8u + sg] = __half2float(__ushort_as_half(ps));
                    }
                    __syncthreads();
                    if (k0 + 256u < width) fetch(k0 + 256u);

                    if (k0 + (wave << 5u) < width) {
                        const uint32_t k_sub0 = (wave << 5u) + (khalf << 3u);
                        const uint32_t k_sub1 = k_sub0 + 16u;
                        const short8_t af0 = __builtin_bit_cast(
                            short8_t, *reinterpret_cast<const uint4*>(smem.p1.sA + lane16 * kP1APitch + k_sub0));
                        const short8_t af1 = __builtin_bit_cast(
                            short8_t, *reinterpret_cast<const uint4*>(smem.p1.sA + lane16 * kP1APitch + k_sub1));
                        const short8_t bf0 = hc_unpack_i8x8_to_short8(
                            *reinterpret_cast<const uint2*>(smem.p1.sW + lane16 * kP1WPitch + k_sub0));
                        const short8_t bf1 = hc_unpack_i8x8_to_short8(
                            *reinterpret_cast<const uint2*>(smem.p1.sW + lane16 * kP1WPitch + k_sub1));
                        float8_t step = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        step = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af0, bf0, step);
                        step = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af1, bf1, step);
                        const float ws = smem.p1.sS[lane16 * 8u + wave];
#pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) {
                            acc[e] = __fmaf_rn(step[e], ws, acc[e]);
                        }
                    }
                }
                __syncthreads();
                const uint32_t e0 = khalf << 3u;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    smem.p1_red.red[(wave * 16u + e0 + e) * 16u + lane16] = acc[e];
                }
                __syncthreads();
                const uint32_t r = tid >> 4u;
                const uint32_t c = tid & 15u;
                if (r < rows) {
                    float sum = 0.0f;
#pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        sum += smem.p1_red.red[(w * 16u + r) * 16u + c];
                    }
                    const float d = bf16_round_f32(sum);
                    const float xs = d * args.silu_scale;
                    const float act = __fdividef(xs, 1.0f + __expf(-xs));
                    down_act_base[static_cast<uint64_t>(r) * args.down_act_stride + n0 + c] = bf16_store(act);
                }
                __syncthreads();
            } else {
                const uint32_t inj_row = task - n_tiles;
                const shelf::bf16_t* inj_w =
                    static_cast<const shelf::bf16_t*>(args.inject_weight) +
                    static_cast<uint64_t>(inj_row) * width;
                shelf::bf16_t* inj_out = static_cast<shelf::bf16_t*>(args.injection);
                const uint32_t chunks8 = width >> 3u;
#pragma clang loop unroll(disable)
                for (uint32_t first = 0u; first < rows; first += 8u) {
                    const uint32_t tile_rows = min(8u, rows - first);
                    float acc[8];
#pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) acc[r] = 0.0f;
                    for (uint32_t c = tid; c < chunks8; c += kHcReadFusedThreads) {
                        const uint32_t k_off = c << 3u;
                        const uint4 wv = *reinterpret_cast<const uint4*>(inj_w + k_off);
                        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            if (r < tile_rows) {
                                const uint4 xv = *reinterpret_cast<const uint4*>(
                                    normed_base + static_cast<uint64_t>(first + r) * args.normed_stride + k_off);
                                const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                                for (uint32_t p = 0u; p < 4u; ++p) {
                                    acc[r] = __fmaf_rn(
                                        __uint_as_float((ww[p] & 0xFFFFu) << 16u),
                                        __uint_as_float((xw[p] & 0xFFFFu) << 16u), acc[r]);
                                    acc[r] = __fmaf_rn(
                                        __uint_as_float(ww[p] & 0xFFFF0000u),
                                        __uint_as_float(xw[p] & 0xFFFF0000u), acc[r]);
                                }
                            }
                        }
                    }
#pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        if (r < tile_rows) {
                            const float ws = hc_warp_sum(acc[r]);
                            if (lane == 0u) smem.p1_red.inj_red[wave * 8u + r] = ws;
                        }
                    }
                    __syncthreads();
                    if (tid < tile_rows) {
                        float sum = 0.0f;
#pragma unroll
                        for (uint32_t w = 0u; w < 8u; ++w) sum += smem.p1_red.inj_red[w * 8u + tid];
                        const float d = bf16_round_f32(sum);
                        const float x = d * args.inject_inv_hc;
                        inj_out[static_cast<uint64_t>(first + tid) * args.injection_stride + inj_row] =
                            bf16_store(__fdividef(args.inject_scale, 1.0f + __expf(-x)));
                    }
                    __syncthreads();
                }
            }
        });
    }

    {
        const shelf::bf16_t* down_act_base = static_cast<const shelf::bf16_t*>(args.down_act);
        const uint8_t* up_codes = static_cast<const uint8_t*>(args.up_codes);
        const uint16_t* up_scales_u16 = static_cast<const uint16_t*>(args.up_scales);
        const shelf::bf16_t* normed_base = static_cast<const shelf::bf16_t*>(args.normed);
        shelf::bf16_t* out_base = static_cast<shelf::bf16_t*>(args.output);

        if (!splitk2_ok && act_in_smem) {
            const uint32_t chunks8_row = args.lowrank >> 3u;
            const uint32_t total_chunks8 = 16u * chunks8_row;
            for (uint32_t idx = tid; idx < total_chunks8; idx += kHcReadFusedThreads) {
                const uint32_t r = idx / chunks8_row;
                const uint32_t c8 = (idx - r * chunks8_row) << 3u;
                *reinterpret_cast<uint4*>(smem.p2.sAct + r * act_pitch + c8) =
                    (r < rows)
                        ? *reinterpret_cast<const uint4*>(
                              down_act_base + static_cast<uint64_t>(r) * args.down_act_stride + c8)
                        : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
        }

        const uint32_t ch_tiles = args.hidden >> 4u;
        const uint32_t up_groups = args.lowrank >> 5u;
        const uint32_t hc_wave = wave & 3u;
        const uint32_t kh_wave = wave >> 2u;
        const uint32_t wr = tid >> 2u;
        const uint32_t wk = (tid & 3u) << 4u;
        const uint32_t sr = tid >> 1u;
        const uint32_t sg = tid & 1u;
        const uint32_t ar = tid >> 3u;
        const uint32_t ak = (tid & 7u) << 3u;
        const uint32_t a_pitch = act_in_smem ? act_pitch : kP2ActTilePitch;
        const uint32_t w_row = (hc_wave << 4u) + lane16;
        const uint32_t e0 = khalf << 3u;

        for (uint32_t ch_tile = bid; ch_tile < ch_tiles; ch_tile += grid_blocks) {
            const uint32_t i0 = ch_tile << 4u;
            const uint64_t up_row = static_cast<uint64_t>(wr >> 4u) * args.hidden + i0 + (wr & 15u);
            const uint64_t s_row = static_cast<uint64_t>(sr >> 4u) * args.hidden + i0 + (sr & 15u);

            uint4 pw = make_uint4(0u, 0u, 0u, 0u);
            uint4 pa = make_uint4(0u, 0u, 0u, 0u);
            uint16_t ps = 0u;

            auto fetch_p2 = [&](uint32_t k0) {
                const uint32_t kw = k0 + wk;
                pw = (kw < args.lowrank)
                         ? *reinterpret_cast<const uint4*>(up_codes + up_row * args.lowrank + kw)
                         : make_uint4(0u, 0u, 0u, 0u);
                if (tid < 128u) {
                    const uint32_t gg = (k0 >> 5u) + sg;
                    ps = (gg < up_groups) ? up_scales_u16[s_row * up_groups + gg] : 0u;
                    if (!act_in_smem) {
                        const uint32_t ka = k0 + ak;
                        pa = (ka < args.lowrank && ar < rows)
                                 ? *reinterpret_cast<const uint4*>(
                                       down_act_base + static_cast<uint64_t>(ar) * args.down_act_stride + ka)
                                 : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };

            float8_t acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            fetch_p2(0u);
            for (uint32_t k0 = 0u; k0 < args.lowrank; k0 += 64u) {
                if (k0 > 0u) __syncthreads();
                uint8_t* wdst = smem.p2.u.gemm.sW + wr * kP2WPitch + wk;
                *reinterpret_cast<uint2*>(wdst) = make_uint2(pw.x, pw.y);
                *reinterpret_cast<uint2*>(wdst + 8u) = make_uint2(pw.z, pw.w);
                if (tid < 128u) {
                    smem.p2.u.gemm.sS[sr * 2u + sg] = __half2float(__ushort_as_half(ps));
                    if (!act_in_smem) {
                        *reinterpret_cast<uint4*>(smem.p2.sAct + ar * kP2ActTilePitch + ak) = pa;
                    }
                }
                __syncthreads();
                if (k0 + 64u < args.lowrank) fetch_p2(k0 + 64u);

                if (k0 + (kh_wave << 5u) < args.lowrank) {
                    const uint32_t k_a0 = (act_in_smem ? k0 : 0u) + (kh_wave << 5u) + (khalf << 3u);
                    const uint32_t k_w0 = (kh_wave << 5u) + (khalf << 3u);
                    const short8_t af0 = __builtin_bit_cast(
                        short8_t, *reinterpret_cast<const uint4*>(smem.p2.sAct + lane16 * a_pitch + k_a0));
                    const short8_t af1 = __builtin_bit_cast(
                        short8_t, *reinterpret_cast<const uint4*>(smem.p2.sAct + lane16 * a_pitch + k_a0 + 16u));
                    const short8_t bf0 = hc_unpack_i8x8_to_short8(
                        *reinterpret_cast<const uint2*>(smem.p2.u.gemm.sW + w_row * kP2WPitch + k_w0));
                    const short8_t bf1 = hc_unpack_i8x8_to_short8(
                        *reinterpret_cast<const uint2*>(smem.p2.u.gemm.sW + w_row * kP2WPitch + k_w0 + 16u));
                    float8_t step = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    step = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af0, bf0, step);
                    step = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af1, bf1, step);
                    const float ws = smem.p2.u.gemm.sS[w_row * 2u + kh_wave];
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        acc[e] = __fmaf_rn(step[e], ws, acc[e]);
                    }
                }
            }

            __syncthreads();
            if (kh_wave == 1u) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    smem.p2.u.red[(hc_wave * 16u + e0 + e) * 16u + lane16] = acc[e];
                }
            }
            __syncthreads();
            if (kh_wave == 0u) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t r = e0 + e;
                    if (r < rows) {
                        const float sum = acc[e] + smem.p2.u.red[(hc_wave * 16u + r) * 16u + lane16];
                        const float gv = bf16_round_f32(sum);
                        const float gate =
                            (args.sigmoid_gate != 0u) ? __fdividef(1.0f, 1.0f + __expf(-gv)) : gv;
                        const float nv = bf16_load(
                            normed_base + static_cast<uint64_t>(r) * args.normed_stride +
                            static_cast<uint64_t>(hc_wave) * args.hidden + i0 + lane16);
                        smem.p2.u.red[(hc_wave * 16u + r) * 16u + lane16] = gate * nv;
                    }
                }
            }
            __syncthreads();
            const uint32_t out_r = tid >> 4u;
            const uint32_t out_c = tid & 15u;
            if (out_r < rows) {
                const float total =
                    smem.p2.u.red[(0u * 16u + out_r) * 16u + out_c] +
                    smem.p2.u.red[(1u * 16u + out_r) * 16u + out_c] +
                    smem.p2.u.red[(2u * 16u + out_r) * 16u + out_c] +
                    smem.p2.u.red[(3u * 16u + out_r) * 16u + out_c];
                out_base[static_cast<uint64_t>(out_r) * args.output_stride + i0 + out_c] =
                    bf16_store(total * 0.25f);
            }
            __syncthreads();
        }
    }
    __syncthreads();
    if (tid == 0u && __scoped_atomic_fetch_add(&args.work->retired, 1u, __ATOMIC_ACQ_REL,
                                               __MEMORY_SCOPE_DEVICE) + 1u == grid_blocks) {
        *args.work = {};
    }
#else
    (void)args;
#endif
}

}  // namespace

bool hyper_up_mix_wide_eligible(const HyperUpMixArgs& args) noexcept {
    if (args.up_weight == nullptr || args.input == nullptr || args.normed == nullptr ||
        args.output == nullptr) return false;
    if (args.input_stride < args.k ||
        args.normed_stride < static_cast<uint64_t>(args.hc) * args.hidden ||
        args.output_stride < args.hidden) return false;
    if (args.hc != 4u) return false;
    const uint32_t min_wide_rows =
        (args.up_is_int8_w32 != 0u && args.act_is_int8_g32 != 0u) ? 8u : 16u;
    if (args.rows <= min_wide_rows || args.hidden == 0u || args.k == 0u) return false;
    if ((args.hidden & 15u) != 0u) return false;
    if ((args.normed_stride & 7u) != 0u || (args.output_stride & 7u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(args.up_weight) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(args.normed) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(args.output) & 15u) != 0u) {
        return false;
    }
    if (args.up_is_int8_w32 != 0u) {
        if (args.up_scales == nullptr) return false;
        if ((args.k & 31u) != 0u) return false;
        if (args.act_is_int8_g32 != 0u) {
            if (args.act_scales == nullptr || args.act_scales_stride < (args.k >> 5u)) return false;
            if ((args.input_stride & 15u) != 0u) return false;
            if ((reinterpret_cast<uintptr_t>(args.input) & 15u) != 0u) return false;
        } else {
            if ((args.input_stride & 3u) != 0u) return false;
            if ((reinterpret_cast<uintptr_t>(args.input) & 7u) != 0u) return false;
        }
    } else {
        if (args.act_is_int8_g32 != 0u) return false;
        if ((args.k & 15u) != 0u) return false;
        if ((args.input_stride & 7u) != 0u) return false;
        if ((reinterpret_cast<uintptr_t>(args.input) & 15u) != 0u) return false;
    }
    return detail::device_supports_gfx12_wmma();
}

hipError_t launch_hyper_up_mix(const HyperUpMixArgs& args, hipStream_t stream) {
    if (args.up_weight == nullptr || args.input == nullptr || args.normed == nullptr ||
        args.output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.rows == 0u || args.hc == 0u || args.hidden == 0u || args.k == 0u) {
        return hipErrorInvalidValue;
    }
    if (args.hc > kUpMixMaxHc) return hipErrorInvalidValue;
    if (args.input_stride < args.k || args.normed_stride < static_cast<uint64_t>(args.hc) * args.hidden ||
        args.output_stride < args.hidden) {
        return hipErrorInvalidValue;
    }
    const bool is_int8_w32 = args.up_is_int8_w32 != 0u;
    if (is_int8_w32 && (args.up_scales == nullptr || (args.k % 32u) != 0u)) {
        return hipErrorInvalidValue;
    }
    if (args.act_is_int8_g32 != 0u &&
        (!is_int8_w32 || args.act_scales == nullptr || args.act_scales_stride < (args.k >> 5u))) {
        return hipErrorInvalidValue;
    }
    static const bool wide_enabled = [] {
        const char* e = std::getenv("SHELF_DISABLE_HYPER_UP_MIX_WIDE");
        return e == nullptr || e[0] == '\0' || e[0] == '0';
    }();
    if (wide_enabled && !is_int8_w32 && args.hc == 4u &&
        args.rows >= 3u && args.rows <= 32u &&
        (args.hidden & 15u) == 0u && (args.k & 31u) == 0u &&
        (args.input_stride & 7u) == 0u && (args.normed_stride & 7u) == 0u &&
        (args.output_stride & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.up_weight) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.input) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.normed) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.output) & 15u) == 0u &&
        detail::device_supports_gfx12_wmma()) {
        const dim3 grid(args.hidden >> 4u, (args.rows + 15u) >> 4u);
        hyper_up_mix_bf16_small_wmma_kernel<<<grid, kHcReadFusedThreads, 0, stream>>>(args);
        return hipGetLastError();
    }
    if (wide_enabled && hyper_up_mix_wide_eligible(args)) {
        constexpr uint32_t kCh = 16u;
        if (is_int8_w32 && args.act_is_int8_g32 != 0u) {
            if (args.rows <= 16u) {
                constexpr uint32_t kTile = 16u;
                const dim3 grid(args.hidden / kCh, 1u + (args.rows - 1u) / kTile);
                hyper_up_mix_wide_w8a8_pq_kernel<4u, kTile, 64u>
                    <<<grid, (kTile / 16u) * 32u, 0, stream>>>(args);
            } else if (args.rows <= 32u) {
                constexpr uint32_t kTile = 32u;
                const dim3 grid(args.hidden / kCh, 1u + (args.rows - 1u) / kTile);
                hyper_up_mix_wide_w8a8_pq_kernel<4u, kTile, 64u>
                    <<<grid, (kTile / 16u) * 32u, 0, stream>>>(args);
            } else if (args.rows <= 64u) {
                constexpr uint32_t kTile = 64u;
                const dim3 grid(args.hidden / kCh, 1u + (args.rows - 1u) / kTile);
                hyper_up_mix_wide_w8a8_pq_kernel<4u, kTile, 64u>
                    <<<grid, (kTile / 16u) * 32u, 0, stream>>>(args);
            } else {
                constexpr uint32_t kTile = 128u;
                const dim3 grid(args.hidden / kCh, 1u + (args.rows - 1u) / kTile);
                hyper_up_mix_wide_w8a8_pq_kernel<4u, kTile, 64u>
                    <<<grid, (kTile / 16u) * 32u, 0, stream>>>(args);
            }
        } else if (is_int8_w32) {
            if (args.rows <= 64u) {
                constexpr uint32_t kTile = 64u;
                const dim3 grid(args.hidden / kCh, 1u + (args.rows - 1u) / kTile);
                hyper_up_mix_wide_w8a8_kernel<4u, kTile>
                    <<<grid, (kTile / 16u) * 32u, 0, stream>>>(args);
            } else {
                constexpr uint32_t kTile = 128u;
                const dim3 grid(args.hidden / kCh, 1u + (args.rows - 1u) / kTile);
                hyper_up_mix_wide_w8a8_kernel<4u, kTile>
                    <<<grid, (kTile / 16u) * 32u, 0, stream>>>(args);
            }
        } else {
            if (args.rows <= 64u) {
                constexpr uint32_t kTile = 64u;
                const dim3 grid(args.hidden / kCh, 1u + (args.rows - 1u) / kTile);
                hyper_up_mix_wide_kernel<4u, kTile>
                    <<<grid, (kTile / 16u) * 32u, 0, stream>>>(args);
            } else {
                constexpr uint32_t kTile = 128u;
                const dim3 grid(args.hidden / kCh, 1u + (args.rows - 1u) / kTile);
                hyper_up_mix_wide_kernel<4u, kTile>
                    <<<grid, (kTile / 16u) * 32u, 0, stream>>>(args);
            }
        }
        return hipGetLastError();
    }
    if (args.act_is_int8_g32 != 0u) return hipErrorNotSupported;
    if (is_int8_w32 && args.hc == 4u && args.rows <= 16u &&
        (args.input_stride & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.input) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.up_weight) & 7u) == 0u) {
        const uint32_t gx = (args.hidden + kUpMixWarps - 1u) / kUpMixWarps;
        if (args.rows == 1u) {
            hyper_up_mix_int8_w32_vec_kernel<1u, true>
                <<<dim3(gx, 1u), kUpMixThreads, 0, stream>>>(args);
        } else if (args.rows == 2u) {
            hyper_up_mix_int8_w32_vec_kernel<2u, true>
                <<<dim3(gx, 1u), kUpMixThreads, 0, stream>>>(args);
        } else if (args.rows <= 4u) {
            hyper_up_mix_int8_w32_vec_kernel<4u, false>
                <<<dim3(gx, 1u), kUpMixThreads, 0, stream>>>(args);
        } else if (args.rows <= 8u) {
            hyper_up_mix_int8_w32_vec_kernel<8u, false>
                <<<dim3(gx, 1u), kUpMixThreads, 0, stream>>>(args);
        } else {
            const uint32_t gy = (args.rows + 7u) / 8u;
            hyper_up_mix_int8_w32_vec_kernel<8u, false>
                <<<dim3(gx, gy), kUpMixThreads, 0, stream>>>(args);
        }
        return hipGetLastError();
    }
    static const bool rows_tile_enabled = [] {
        const char* e = std::getenv("SHELF_HYPER_UP_MIX_ROWS");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    if (rows_tile_enabled && args.rows <= 8u) {
        constexpr uint32_t kRowsTile = 8u;
        const dim3 grid((args.hidden + kUpMixWarps - 1u) / kUpMixWarps,
                        (args.rows + kRowsTile - 1u) / kRowsTile);
        if (is_int8_w32) {
            hyper_up_mix_rows_kernel<kRowsTile, true><<<grid, kUpMixThreads, 0, stream>>>(args);
        } else {
            hyper_up_mix_rows_kernel<kRowsTile, false><<<grid, kUpMixThreads, 0, stream>>>(args);
        }
        return hipGetLastError();
    }
    const dim3 grid((args.hidden + kUpMixWarps - 1u) / kUpMixWarps, args.rows);
    if (is_int8_w32) {
        hyper_up_mix_kernel<true><<<grid, kUpMixThreads, 0, stream>>>(args);
    } else {
        hyper_up_mix_kernel<false><<<grid, kUpMixThreads, 0, stream>>>(args);
    }
    return hipGetLastError();
}

hipError_t launch_hyper_mix(const HyperMixArgs& args, hipStream_t stream) {
    if (args.gate == nullptr || args.normed == nullptr || args.output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.rows == 0u || args.hc == 0u || args.hidden == 0u) return hipErrorInvalidValue;
    if (args.gate_stride < static_cast<uint64_t>(args.hc) * args.hidden ||
        args.normed_stride < static_cast<uint64_t>(args.hc) * args.hidden ||
        args.output_stride < args.hidden) {
        return hipErrorInvalidValue;
    }
    const bool vec_ok =
        (args.hidden & 7u) == 0u && (args.gate_stride & 7u) == 0u &&
        (args.normed_stride & 7u) == 0u && (args.output_stride & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.gate) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.normed) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.output) & 15u) == 0u;
    if (vec_ok) {
        hyper_mix_vec8_kernel<<<args.rows, kBlock, 0, stream>>>(args);
    } else {
        hyper_mix_kernel<<<args.rows, kBlock, 0, stream>>>(args);
    }
    return hipGetLastError();
}

hipError_t launch_hyper_inject(const HyperInjectArgs& args, hipStream_t stream) {
    if (args.input == nullptr || args.output == nullptr) return hipErrorInvalidValue;
    if (args.rows == 0u || args.hc == 0u || args.inverse_hc == 0.0f)
        return hipErrorInvalidValue;
    if (args.input_stride < args.hc || args.output_stride < args.hc)
        return hipErrorInvalidValue;
    hyper_inject_kernel<<<args.rows, 64, 0, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_hyper_apply(const HyperApplyArgs& args, hipStream_t stream) {
    if (args.raw == nullptr || args.y == nullptr || args.injection == nullptr ||
        args.output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.rows == 0u || args.hc == 0u || args.hidden == 0u) return hipErrorInvalidValue;
    if (args.raw_stride < static_cast<uint64_t>(args.hc) * args.hidden || args.y_stride < args.hidden ||
        args.injection_stride < args.hc ||
        args.output_stride < static_cast<uint64_t>(args.hc) * args.hidden) {
        return hipErrorInvalidValue;
    }
    const bool vec_ok =
        (args.hidden % 8u) == 0u && (args.raw_stride % 8u) == 0u &&
        (args.y_stride % 8u) == 0u && (args.output_stride % 8u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.raw) % 16u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.y) % 16u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.output) % 16u) == 0u;
    if (vec_ok) {
        hyper_apply_vec_kernel<<<args.rows, kBlock, 0, stream>>>(args);
    } else {
        hyper_apply_kernel<<<args.rows, kBlock, 0, stream>>>(args);
    }
    return hipGetLastError();
}

hipError_t launch_hyper_apply_rmsnorm(const HyperApplyRmsNormArgs& args, hipStream_t stream) {
    if (args.raw == nullptr || args.y == nullptr || args.injection == nullptr ||
        args.weight == nullptr || args.apply_output == nullptr ||
        args.norm_output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.rows == 0u || args.hc == 0u || args.hidden == 0u) return hipErrorInvalidValue;
    const uint64_t width = static_cast<uint64_t>(args.hc) * args.hidden;
    if (args.raw_stride < width || args.y_stride < args.hidden ||
        args.injection_stride < args.hc || args.apply_output_stride < width ||
        args.norm_output_stride < width) {
        return hipErrorInvalidValue;
    }
    const bool want_quant = (args.quant_codes != nullptr || args.quant_scales != nullptr);
    const bool want_inject = (args.inject_weight != nullptr || args.inject_output != nullptr);
    if (want_quant) {
        if (args.quant_codes == nullptr || args.quant_scales == nullptr) {
            return hipErrorInvalidValue;
        }
        if ((args.hidden % 32u) != 0u) return hipErrorInvalidValue;
        if (args.quant_codes_stride < width || args.quant_scales_stride < (width >> 5u)) {
            return hipErrorInvalidValue;
        }
        if ((reinterpret_cast<uintptr_t>(args.quant_codes) & 3u) != 0u ||
            (args.quant_codes_stride & 3u) != 0u) {
            return hipErrorInvalidValue;
        }
    }
    if (want_inject) {
        if (args.inject_weight == nullptr || args.inject_output == nullptr ||
            args.inject_output_stride < args.hc) {
            return hipErrorInvalidValue;
        }
    }
    const bool hc4_single_ok =
        args.hc == 4u && args.hidden > 512u && args.hidden <= 2048u && (args.hidden & 3u) == 0u &&
        (args.raw_stride & 3u) == 0u && (args.y_stride & 3u) == 0u &&
        (args.apply_output_stride & 3u) == 0u && (args.norm_output_stride & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.raw) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.y) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.weight) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.apply_output) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(args.norm_output) & 7u) == 0u &&
        (!want_quant ||
         ((args.hidden & 31u) == 0u && (reinterpret_cast<uintptr_t>(args.quant_codes) & 3u) == 0u &&
          (args.quant_codes_stride & 3u) == 0u)) &&
        (!want_inject || (reinterpret_cast<uintptr_t>(args.inject_weight) & 7u) == 0u);
    if (hc4_single_ok && (want_inject || args.rows > 16u)) {
        if (want_quant && want_inject) {
            hyper_apply_rmsnorm_hc4_single_kernel<true, true><<<args.rows, 256u, 0, stream>>>(args);
        } else if (want_quant) {
            hyper_apply_rmsnorm_hc4_single_kernel<true, false><<<args.rows, 256u, 0, stream>>>(args);
        } else if (want_inject) {
            hyper_apply_rmsnorm_hc4_single_kernel<false, true><<<args.rows, 256u, 0, stream>>>(args);
        } else {
            hyper_apply_rmsnorm_hc4_single_kernel<false, false><<<args.rows, 256u, 0, stream>>>(args);
        }
        return hipGetLastError();
    }
    if (want_inject) return hipErrorNotSupported;
    const uint64_t grid64 = static_cast<uint64_t>(args.rows) * args.hc;
    if (grid64 > UINT32_MAX) return hipErrorInvalidValue;
    const uint32_t grid = static_cast<uint32_t>(grid64);
    const uint32_t chunks = args.hidden / 4u + (args.hidden % 4u != 0u);
    if (want_quant) {
        if (chunks <= 32u) {
            hyper_apply_rmsnorm_kernel<32u, true><<<grid, 32u, 0, stream>>>(args);
        } else if (chunks <= 64u) {
            hyper_apply_rmsnorm_kernel<64u, true><<<grid, 64u, 0, stream>>>(args);
        } else if (chunks <= 128u) {
            hyper_apply_rmsnorm_kernel<128u, true><<<grid, 128u, 0, stream>>>(args);
        } else {
            hyper_apply_rmsnorm_kernel<256u, true><<<grid, 256u, 0, stream>>>(args);
        }
    } else {
        if (chunks <= 32u) {
            hyper_apply_rmsnorm_kernel<32u, false><<<grid, 32u, 0, stream>>>(args);
        } else if (chunks <= 64u) {
            hyper_apply_rmsnorm_kernel<64u, false><<<grid, 64u, 0, stream>>>(args);
        } else if (chunks <= 128u) {
            hyper_apply_rmsnorm_kernel<128u, false><<<grid, 128u, 0, stream>>>(args);
        } else {
            hyper_apply_rmsnorm_kernel<256u, false><<<grid, 256u, 0, stream>>>(args);
        }
    }
    return hipGetLastError();
}

hipError_t launch_rmsnorm_oneplus_quant_int8_g32(
    const RmsNormQuantInt8G32Args& args, hipStream_t stream) {
    if (args.input == nullptr || args.weight == nullptr || args.norm_output == nullptr ||
        args.quant_codes == nullptr || args.quant_scales == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.rows == 0u || args.hc == 0u || args.hidden == 0u || (args.hidden % 32u) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint64_t width = static_cast<uint64_t>(args.hc) * args.hidden;
    if (width > UINT32_MAX || args.input_stride < width || args.norm_output_stride < width ||
        args.quant_codes_stride < width || args.quant_scales_stride < (width >> 5u)) {
        return hipErrorInvalidValue;
    }
    if ((reinterpret_cast<uintptr_t>(args.quant_codes) & 3u) != 0u ||
        (args.quant_codes_stride & 3u) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint64_t grid64 = static_cast<uint64_t>(args.rows) * args.hc;
    if (grid64 > UINT32_MAX) return hipErrorInvalidValue;
    const uint32_t grid = static_cast<uint32_t>(grid64);
    const uint32_t chunks = args.hidden >> 2u;
    if (chunks <= 32u) {
        rmsnorm_oneplus_quant_int8_g32_kernel<32u><<<grid, 32u, 0, stream>>>(args);
    } else if (chunks <= 64u) {
        rmsnorm_oneplus_quant_int8_g32_kernel<64u><<<grid, 64u, 0, stream>>>(args);
    } else if (chunks <= 128u) {
        rmsnorm_oneplus_quant_int8_g32_kernel<128u><<<grid, 128u, 0, stream>>>(args);
    } else {
        rmsnorm_oneplus_quant_int8_g32_kernel<256u><<<grid, 256u, 0, stream>>>(args);
    }
    return hipGetLastError();
}

bool hyper_read_fused_eligible(const HyperReadFusedArgs& args) noexcept {
    if (args.work == nullptr || args.normed == nullptr || args.down_codes == nullptr || args.down_scales == nullptr ||
        args.down_act == nullptr || args.up_codes == nullptr || args.up_scales == nullptr ||
        args.output == nullptr) {
        return false;
    }
    if (args.rows == 0u || args.rows > 16u || args.hc != 4u) return false;
    if (args.hidden == 0u || (args.hidden & 31u) != 0u) return false;
    if (args.lowrank == 0u || args.lowrank > UINT32_MAX - 64u || (args.lowrank & 31u) != 0u) return false;
    const uint64_t width = static_cast<uint64_t>(args.hc) * args.hidden;
    if (width > UINT32_MAX - 256u || (width & 127u) != 0u) return false;
    if (args.normed_stride < width || (args.normed_stride & 7u) != 0u) return false;
    if (args.down_act_stride < args.lowrank || (args.down_act_stride & 7u) != 0u) return false;
    if (args.output_stride < args.hidden) return false;
    if ((reinterpret_cast<uintptr_t>(args.normed) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(args.down_codes) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(args.down_act) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(args.up_codes) & 7u) != 0u) {
        return false;
    }
    if (args.raw_input != nullptr) {
        if (args.norm_weight == nullptr) return false;
        if (args.raw_stride < width || (args.raw_stride & 7u) != 0u) return false;
        if ((reinterpret_cast<uintptr_t>(args.raw_input) & 7u) != 0u ||
            (reinterpret_cast<uintptr_t>(args.norm_weight) & 7u) != 0u) {
            return false;
        }
    }
    if (args.inject_weight != nullptr) {
        if (args.injection == nullptr || args.injection_stride < args.hc) return false;
        if ((reinterpret_cast<uintptr_t>(args.inject_weight) & 15u) != 0u) return false;
        if (args.inject_inv_hc == 0.0f) return false;
    }
    return true;
}

hipError_t launch_hyper_read_fused_int8_w32(
    const HyperReadFusedArgs& args, hipStream_t stream) {
    if (!hyper_read_fused_eligible(args)) return hipErrorNotSupported;
    constexpr uint32_t grid = 64u;
    if (args.rows >= 3u && detail::device_supports_gfx12_wmma() &&
        (reinterpret_cast<uintptr_t>(args.up_codes) & 15u) == 0u) {
        hyper_read_fused_int8_w32_wmma_kernel<<<grid, kHcReadFusedThreads, 0, stream>>>(args);
        return hipGetLastError();
    }
    if (args.rows == 1u) {
        hyper_read_fused_int8_w32_kernel<1u, true><<<grid, kHcReadFusedThreads, 0, stream>>>(args);
    } else if (args.rows == 2u) {
        hyper_read_fused_int8_w32_kernel<2u, true><<<grid, kHcReadFusedThreads, 0, stream>>>(args);
    } else if (args.rows == 4u) {
        hyper_read_fused_int8_w32_kernel<4u, true><<<grid, kHcReadFusedThreads, 0, stream>>>(args);
    } else if (args.rows < 4u) {
        hyper_read_fused_int8_w32_kernel<4u, false><<<grid, kHcReadFusedThreads, 0, stream>>>(args);
    } else if (args.rows == 8u) {
        hyper_read_fused_int8_w32_kernel<8u, true><<<grid, kHcReadFusedThreads, 0, stream>>>(args);
    } else if (args.rows < 8u) {
        hyper_read_fused_int8_w32_kernel<8u, false><<<grid, kHcReadFusedThreads, 0, stream>>>(args);
    } else {
        hyper_read_fused_int8_w32_kernel<16u, false>
            <<<grid, kHcReadFusedThreads, 0, stream>>>(args);
    }
    return hipGetLastError();
}

}  // namespace shelf::kernel
