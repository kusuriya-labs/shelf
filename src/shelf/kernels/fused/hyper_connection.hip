#include <shelf/kernels/fused/hyper_connection.h>

#include <shelf/core/memory/types.h>
#include <shelf/kernels/optimized/detail/rmsnorm_device.h>

#include <hip/hip_bf16.h>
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

// Sigmoid is fused into the stream reduction so the [rows, hc * hidden] gate buffer is
// written once and read once.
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

constexpr uint32_t kUpMixWarps = 8u;
constexpr uint32_t kUpMixThreads = kUpMixWarps * 32u;
constexpr uint32_t kUpMixMaxHc = kHyperUpMixMaxHc;

__device__ __forceinline__ float bf16_round_f32(float value) {
    return __uint_as_float(static_cast<std::uint32_t>(
                               __bfloat16_as_ushort(__float2bfloat16(value)))
                           << 16);
}

__global__ __launch_bounds__(kUpMixThreads) void hyper_up_mix_kernel(HyperUpMixArgs args) {
    const uint32_t row = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i = blockIdx.x * kUpMixWarps + warp;
    if (row >= args.rows || i >= args.hidden) return;
    const shelf::bf16_t* input = static_cast<const shelf::bf16_t*>(args.input) +
                                 static_cast<std::uint64_t>(row) * args.input_stride;
    const shelf::bf16_t* up = static_cast<const shelf::bf16_t*>(args.up_weight);
    float gate_sum[kUpMixMaxHc];
    #pragma unroll
    for (uint32_t h = 0u; h < kUpMixMaxHc; ++h) gate_sum[h] = 0.0f;
    for (uint32_t kk = lane; kk < args.k; kk += 32u) {
        const float x = bf16_load(input + kk);
        #pragma unroll
        for (uint32_t h = 0u; h < kUpMixMaxHc; ++h) {
            if (h < args.hc)
                gate_sum[h] += bf16_load(up +
                    static_cast<std::uint64_t>(h * args.hidden + i) * args.k + kk) * x;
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

// Decode-sized row batches: one warp keeps every row of the tile for one hidden index,
// so the [hc, hidden, k] up weight is loaded once for all rows instead of once per row.
template <uint32_t kRowsTile>
__global__ __launch_bounds__(kUpMixThreads) void hyper_up_mix_rows_kernel(
    HyperUpMixArgs args) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i = blockIdx.x * kUpMixWarps + warp;
    const uint32_t row0 = blockIdx.y * kRowsTile;
    if (i >= args.hidden || row0 >= args.rows) return;
    const uint32_t rows = min(kRowsTile, args.rows - row0);
    const shelf::bf16_t* up = static_cast<const shelf::bf16_t*>(args.up_weight);
    float gate_sum[kRowsTile][kUpMixMaxHc];
    #pragma unroll
    for (uint32_t r = 0u; r < kRowsTile; ++r)
        #pragma unroll
        for (uint32_t h = 0u; h < kUpMixMaxHc; ++h) gate_sum[r][h] = 0.0f;
    for (uint32_t kk = lane; kk < args.k; kk += 32u) {
        float w[kUpMixMaxHc];
        #pragma unroll
        for (uint32_t h = 0u; h < kUpMixMaxHc; ++h)
            w[h] = h < args.hc
                ? bf16_load(up + (static_cast<std::uint64_t>(h * args.hidden + i) * args.k) + kk)
                : 0.0f;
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

// Scale(1/hc) -> Sigmoid -> Scale(2) in one pass.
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

__device__ __forceinline__ float hc_bits_load(uint32_t bits) {
    return __uint_as_float(bits << 16u);
}

__device__ __forceinline__ uint32_t hc_bits_store(float value) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(value)));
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

template <uint32_t kBlockThreads>
__global__ __launch_bounds__(kBlockThreads) void hyper_apply_rmsnorm_kernel(
    HyperApplyRmsNormArgs args) {
    constexpr uint32_t kMaxCachedChunks = 4u;
    const uint32_t work = blockIdx.x;
    const uint32_t row = work / args.hc;
    const uint32_t h = work - row * args.hc;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t num_waves = kBlockThreads >> 5u;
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

    const bool raw_aligned = (reinterpret_cast<uintptr_t>(raw_ptr) & 7u) == 0u;
    const bool y_aligned = (reinterpret_cast<uintptr_t>(y_ptr) & 7u) == 0u;
    const bool apply_aligned = (reinterpret_cast<uintptr_t>(apply_ptr) & 7u) == 0u;
    const bool norm_aligned = (reinterpret_cast<uintptr_t>(norm_ptr) & 7u) == 0u;
    const bool weight_aligned = (reinterpret_cast<uintptr_t>(weight_ptr) & 7u) == 0u;

    const float gate = __bfloat162float(*inj_ptr);

    __shared__ float wave_sums[8];
    detail::RmsF32x4 cached[kMaxCachedChunks];
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint32_t chunk = 0u;

    for (uint32_t base = tid * 4u; base < args.hidden; base += kBlockThreads * 4u, ++chunk) {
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
        if (chunk < kMaxCachedChunks) cached[chunk] = x;
        sum0 += x.x0 * x.x0;
        sum1 += x.x1 * x.x1;
        sum0 += x.x2 * x.x2;
        sum1 += x.x3 * x.x3;
    }

    float total = detail::rms_wave_reduce_sum(sum0 + sum1);
    if (lane == 0u) wave_sums[wave] = total;
    __syncthreads();

    if (wave == 0u) {
        float block_sum = (lane < num_waves) ? wave_sums[lane] : 0.0f;
        block_sum = detail::rms_wave_reduce_sum(block_sum);
        if (lane == 0u) {
            wave_sums[0] = rsqrtf(block_sum / static_cast<float>(args.hidden) + args.eps);
        }
    }
    __syncthreads();

    const float inv = wave_sums[0];
    chunk = 0u;

    for (uint32_t base = tid * 4u; base < args.hidden; base += kBlockThreads * 4u, ++chunk) {
        const bool full = (base + 4u <= args.hidden);
        detail::RmsF32x4 x;
        if (chunk < kMaxCachedChunks) {
            x = cached[chunk];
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
            if (norm_aligned) {
                detail::rms_store_bf16_x4(norm_ptr + base, outv);
            } else {
                norm_ptr[base + 0u] = __float2bfloat16(outv.x0);
                norm_ptr[base + 1u] = __float2bfloat16(outv.x1);
                norm_ptr[base + 2u] = __float2bfloat16(outv.x2);
                norm_ptr[base + 3u] = __float2bfloat16(outv.x3);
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

}  // namespace

hipError_t launch_hyper_up_mix(const HyperUpMixArgs& args, hipStream_t stream) {
    if (args.up_weight == nullptr || args.input == nullptr || args.normed == nullptr ||
        args.output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.rows == 0u || args.hc == 0u || args.hidden == 0u || args.k == 0u) {
        return hipErrorInvalidValue;
    }
    if (args.hc > kUpMixMaxHc) return hipErrorInvalidValue;
    if (args.input_stride < args.k || args.normed_stride < args.hc * args.hidden ||
        args.output_stride < args.hidden) {
        return hipErrorInvalidValue;
    }
    static const bool rows_tile_enabled = [] {
        const char* e = std::getenv("SHELF_HYPER_UP_MIX_ROWS");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    if (rows_tile_enabled && args.rows <= 8u) {
        constexpr uint32_t kRowsTile = 8u;
        const dim3 grid((args.hidden + kUpMixWarps - 1u) / kUpMixWarps,
                        (args.rows + kRowsTile - 1u) / kRowsTile);
        hyper_up_mix_rows_kernel<kRowsTile><<<grid, kUpMixThreads, 0, stream>>>(args);
        return hipGetLastError();
    }
    const dim3 grid((args.hidden + kUpMixWarps - 1u) / kUpMixWarps, args.rows);
    hyper_up_mix_kernel<<<grid, kUpMixThreads, 0, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_hyper_mix(const HyperMixArgs& args, hipStream_t stream) {
    if (args.gate == nullptr || args.normed == nullptr || args.output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.rows == 0u || args.hc == 0u || args.hidden == 0u) return hipErrorInvalidValue;
    if (args.gate_stride < args.hc * args.hidden ||
        args.normed_stride < args.hc * args.hidden ||
        args.output_stride < args.hidden) {
        return hipErrorInvalidValue;
    }
    hyper_mix_kernel<<<args.rows, kBlock, 0, stream>>>(args);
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
    if (args.raw_stride < args.hc * args.hidden || args.y_stride < args.hidden ||
        args.injection_stride < args.hc ||
        args.output_stride < args.hc * args.hidden) {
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
    const uint64_t grid64 = static_cast<uint64_t>(args.rows) * args.hc;
    if (grid64 > UINT32_MAX) return hipErrorInvalidValue;
    const uint32_t grid = static_cast<uint32_t>(grid64);
    const uint32_t chunks = (args.hidden + 3u) / 4u;
    if (chunks <= 32u) {
        hyper_apply_rmsnorm_kernel<32u><<<grid, 32u, 0, stream>>>(args);
    } else if (chunks <= 64u) {
        hyper_apply_rmsnorm_kernel<64u><<<grid, 64u, 0, stream>>>(args);
    } else if (chunks <= 128u) {
        hyper_apply_rmsnorm_kernel<128u><<<grid, 128u, 0, stream>>>(args);
    } else {
        hyper_apply_rmsnorm_kernel<256u><<<grid, 256u, 0, stream>>>(args);
    }
    return hipGetLastError();
}

}  // namespace shelf::kernel
