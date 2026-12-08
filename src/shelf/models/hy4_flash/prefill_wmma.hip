#include <shelf/models/hy4_flash/linear.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstddef>

namespace {
using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using int32x8_t = int32_t __attribute__((ext_vector_type(8)));
using uint32x4_t = uint32_t __attribute__((ext_vector_type(4)));

constexpr uint32_t kWaves = 8u;
constexpr uint32_t kWaveRows = 16u;

__device__ __forceinline__ int32x2_t load_unaligned_tile(const int8_t* data) {
    int32x2_t tile;
    __builtin_memcpy(&tile, data, sizeof(tile));
    return tile;
}

__device__ __forceinline__ void prefill_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <uint32_t MT, uint32_t NT, uint32_t WM, bool kFullRows, uint32_t kSwizzle>
__global__ void __launch_bounds__(kWaves * 32u) exl3_mul24_prefill_wmma_lds_kernel(
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    uint32_t code_stride,
    uint32_t scale_stride_floats,
    const int8_t* __restrict__ weights,
    float* __restrict__ yprime,
    uint32_t row_base,
    uint32_t rows,
    uint32_t n,
    uint32_t k,
    uint32_t split_groups) {
    constexpr uint32_t kBlockM = WM * MT * kWaveRows;
    constexpr uint32_t kBlockN = (kWaves / WM) * NT * 16u;
    constexpr uint32_t kLoadRowsPerPass = 32u;
    constexpr uint32_t kLoadPasses = kBlockM / kLoadRowsPerPass;

    __shared__ __align__(16) union {
        int32x2_t xbuf[kBlockM * 16u];
        float ybuf[32u * kBlockN];
    } lds;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t wave_m = wave % WM;
    const uint32_t wave_n = wave / WM;

    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    if constexpr (kSwizzle > 1u) {
        const uint32_t width = gridDim.x;
        const uint32_t lin = bx + width * by;
        const uint32_t row = lin / (width * kSwizzle);
        const uint32_t rem = lin - row * (width * kSwizzle);
        bx = rem / kSwizzle;
        by = row * kSwizzle + (rem - bx * kSwizzle);
    }
    const uint32_t cta_m0 = row_base + by * kBlockM;
    const uint32_t m0 = cta_m0 + wave_m * (MT * kWaveRows);
    const uint32_t n_base = bx * kBlockN + wave_n * (NT * 16u);
    const uint32_t n_tile = n_base >> 4u;

    const uint32_t sub = tid & 7u;
    const uint32_t row_base_t = tid >> 3u;
    const uint32_t k_tiles = k >> 4u;
    const size_t w_nt_stride = static_cast<size_t>(k_tiles) * 256u;

    float accum[MT][NT][8];
    #pragma unroll
    for (uint32_t mt = 0u; mt < MT; ++mt)
        #pragma unroll
        for (uint32_t nt = 0u; nt < NT; ++nt)
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) accum[mt][nt][i] = 0.0f;

    const uint32_t first_group = blockIdx.z * split_groups;
    const uint32_t last_group = first_group + split_groups;
    yprime += static_cast<size_t>(blockIdx.z) * rows * n;
    const int8_t* const w_base =
        weights + static_cast<size_t>(n_tile) * w_nt_stride + static_cast<size_t>(lane) * 8u;

    for (uint32_t g = first_group; g < last_group; ++g) {
        if (g != first_group) prefill_lds_barrier();
        const size_t k_off = static_cast<size_t>(g) * 128u + sub * 16u;
        #pragma unroll
        for (uint32_t p = 0u; p < kLoadPasses; ++p) {
            const uint32_t m = cta_m0 + p * kLoadRowsPerPass + row_base_t;
            uint32x4_t vl;
            if constexpr (kFullRows) {
                vl = *reinterpret_cast<const uint32x4_t*>(
                    codes + static_cast<size_t>(m) * code_stride + k_off);
            } else {
                vl = m < rows
                    ? *reinterpret_cast<const uint32x4_t*>(
                          codes + static_cast<size_t>(m) * code_stride + k_off)
                    : uint32x4_t{0u, 0u, 0u, 0u};
            }
            const uint32_t r = p * kLoadRowsPerPass + row_base_t;
            const uint32_t r_swiz = r & 15u;
            const uint32_t q0 = sub * 2u;
            lds.xbuf[r * 16u + (q0 ^ r_swiz)] =
                int32x2_t{static_cast<int32_t>(vl[0]), static_cast<int32_t>(vl[1])};
            lds.xbuf[r * 16u + ((q0 + 1u) ^ r_swiz)] =
                int32x2_t{static_cast<int32_t>(vl[2]), static_cast<int32_t>(vl[3])};
        }
        prefill_lds_barrier();

        int32x8_t acc[MT][NT];
        #pragma unroll
        for (uint32_t mt = 0u; mt < MT; ++mt)
            #pragma unroll
            for (uint32_t nt = 0u; nt < NT; ++nt)
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) acc[mt][nt][i] = 0;

        const size_t wg_off = static_cast<size_t>(g) * 8u * 256u;
        int32x2_t b_cur[NT];
        #pragma unroll
        for (uint32_t nt = 0u; nt < NT; ++nt)
            b_cur[nt] = *reinterpret_cast<const int32x2_t*>(w_base + nt * w_nt_stride + wg_off);
        #pragma unroll 2
        for (uint32_t s = 0u; s < 8u; ++s) {
            int32x2_t b_next[NT];
            if (s < 7u) {
                const size_t ws_off = wg_off + static_cast<size_t>(s + 1u) * 256u;
                #pragma unroll
                for (uint32_t nt = 0u; nt < NT; ++nt)
                    b_next[nt] = *reinterpret_cast<const int32x2_t*>(w_base + nt * w_nt_stride + ws_off);
            }
            const uint32_t swiz = (s * 2u + half) ^ col;
            #pragma unroll
            for (uint32_t mt = 0u; mt < MT; ++mt) {
                const int32x2_t a = lds.xbuf[(wave_m * (MT * kWaveRows) + mt * kWaveRows + col) * 16u + swiz];
                #pragma unroll
                for (uint32_t nt = 0u; nt < NT; ++nt)
                    acc[mt][nt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, b_cur[nt], true, a, acc[mt][nt], false);
            }
            if (s < 7u) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < NT; ++nt) b_cur[nt] = b_next[nt];
            }
        }

        #pragma unroll
        for (uint32_t mt = 0u; mt < MT; ++mt) {
            const uint32_t m = m0 + mt * kWaveRows + col;
            const float scale = (kFullRows || m < rows)
                ? scales[static_cast<size_t>(m) * scale_stride_floats + g]
                : 0.0f;
            #pragma unroll
            for (uint32_t nt = 0u; nt < NT; ++nt)
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i)
                    accum[mt][nt][i] = fmaf(static_cast<float>(acc[mt][nt][i]), scale, accum[mt][nt][i]);
        }
    }

    const float gs = ::shelf::quantization::exl3::kExl3Int8GridStep;
    const uint32_t col_swiz = col & 7u;
    const uint32_t cta_n0 = bx * kBlockN;
    #pragma unroll
    for (uint32_t w = 0u; w < WM; ++w) {
        #pragma unroll
        for (uint32_t mb = 0u; mb < MT; mb += 2u) {
            prefill_lds_barrier();
            if (wave_m == w) {
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    const uint32_t mt = mb + mi;
                    const uint32_t gr = mi * kWaveRows + col;
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < NT; ++nt) {
                        const uint32_t base_c4 = (wave_n * NT + nt) * 4u + half * 2u;
                        const uint32_t s0 = (base_c4 + 0u) ^ col_swiz;
                        const uint32_t s1 = (base_c4 + 1u) ^ col_swiz;
                        *reinterpret_cast<float4*>(lds.ybuf + gr * kBlockN + (s0 << 2u)) =
                            float4{accum[mt][nt][0] * gs, accum[mt][nt][1] * gs,
                                   accum[mt][nt][2] * gs, accum[mt][nt][3] * gs};
                        *reinterpret_cast<float4*>(lds.ybuf + gr * kBlockN + (s1 << 2u)) =
                            float4{accum[mt][nt][4] * gs, accum[mt][nt][5] * gs,
                                   accum[mt][nt][6] * gs, accum[mt][nt][7] * gs};
                    }
                }
            }
            prefill_lds_barrier();
            #pragma unroll
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                const uint32_t r_local = wave * 4u + ri;
                const uint32_t m = cta_m0 + (w * MT + mb) * kWaveRows + r_local;
                if (!kFullRows && m >= rows) continue;
                const uint32_t c4 = lane ^ (r_local & 7u);
                const float4 v = *reinterpret_cast<const float4*>(lds.ybuf + r_local * kBlockN + (c4 << 2u));
                *reinterpret_cast<float4*>(yprime + static_cast<size_t>(m) * n + cta_n0 + lane * 4u) = v;
            }
        }
    }
}

template <uint32_t MT, uint32_t NT, uint32_t WM, uint32_t kSwizzle>
hipError_t launch_tiles_lds(const int8_t* codes, const float* scales, uint32_t code_stride,
                            uint32_t scale_stride_bytes, const int8_t* weights, float* yprime,
                            uint32_t rows, uint32_t n, uint32_t k, hipStream_t stream, uint32_t splits) {
    constexpr uint32_t kRowsPerCta = WM * MT * kWaveRows;
    constexpr uint32_t kOutPerCta = (kWaves / WM) * NT * 16u;
    const uint32_t full = rows / kRowsPerCta;
    const uint32_t tail = rows - full * kRowsPerCta;
    const uint32_t split_groups = k / 128u / splits;
    if (full != 0u) {
        const bool swizzled = (kSwizzle > 1u) && ((full % kSwizzle) == 0u);
        if (swizzled) {
            exl3_mul24_prefill_wmma_lds_kernel<MT, NT, WM, true, kSwizzle>
                <<<dim3(n / kOutPerCta, full, splits), kWaves * 32u, 0, stream>>>(
                    codes, scales, code_stride, scale_stride_bytes / 4u, weights, yprime, 0u, rows, n, k,
                    split_groups);
        } else {
            exl3_mul24_prefill_wmma_lds_kernel<MT, NT, WM, true, 1u>
                <<<dim3(n / kOutPerCta, full, splits), kWaves * 32u, 0, stream>>>(
                    codes, scales, code_stride, scale_stride_bytes / 4u, weights, yprime, 0u, rows, n, k,
                    split_groups);
        }
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) return e;
    }
    if (tail != 0u) {
        const uint32_t tail_blocks = (tail + kRowsPerCta - 1u) / kRowsPerCta;
        exl3_mul24_prefill_wmma_lds_kernel<MT, NT, WM, false, 1u>
            <<<dim3(n / kOutPerCta, tail_blocks, splits), kWaves * 32u, 0, stream>>>(
                codes, scales, code_stride, scale_stride_bytes / 4u, weights, yprime,
                full * kRowsPerCta, rows, n, k, split_groups);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) return e;
    }
    return hipSuccess;
}


template <uint32_t MT, uint32_t NT, uint32_t WM, bool kFullRows, uint32_t kSwizzle>
__global__ void __launch_bounds__(kWaves * 32u) exl3_mul24_prefill_wmma_kernel(
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    uint32_t code_stride,
    uint32_t scale_stride_floats,
    const int8_t* __restrict__ weights,
    float* __restrict__ yprime,
    uint32_t row_base,
    uint32_t rows,
    uint32_t n,
    uint32_t k,
    uint32_t split_groups) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t wave_m = wave % WM;
    const uint32_t wave_n = wave / WM;
    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    if constexpr (kSwizzle > 1u) {
        const uint32_t width = gridDim.x;
        const uint32_t lin = bx + width * by;
        const uint32_t row = lin / (width * kSwizzle);
        const uint32_t rem = lin - row * (width * kSwizzle);
        bx = rem / kSwizzle;
        by = row * kSwizzle + (rem - bx * kSwizzle);
    }
    const uint32_t m0 = row_base + by * (WM * MT * kWaveRows) + wave_m * (MT * kWaveRows);
    const uint32_t n_base = bx * ((kWaves / WM) * NT * 16u) + wave_n * (NT * 16u);
    const uint32_t n_tile = n_base >> 4u;

    float accum[MT][NT][8];
    #pragma unroll
    for (uint32_t mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (uint32_t nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (uint32_t i = 0; i < 8; ++i) accum[mt][nt][i] = 0.0f;

    const uint32_t first_group = blockIdx.z * split_groups;
    const uint32_t last_group = first_group + split_groups;
    yprime += static_cast<size_t>(blockIdx.z) * rows * n;
    for (uint32_t g = first_group; g < last_group; ++g) {
        int32x8_t acc[MT][NT];
        #pragma unroll
        for (uint32_t mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (uint32_t nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (uint32_t i = 0; i < 8; ++i) acc[mt][nt][i] = 0;

        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            int32x2_t b[NT];
            #pragma unroll
            for (uint32_t nt = 0; nt < NT; ++nt) {
                b[nt] = load_unaligned_tile(
                    weights + (static_cast<size_t>(n_tile + nt) * (k >> 4u) + g * 8u + s) * 256u +
                        static_cast<size_t>(lane) * 8u);
            }
            #pragma unroll
            for (uint32_t mt = 0; mt < MT; ++mt) {
                const uint32_t m = m0 + mt * kWaveRows + col;
                int32x2_t a;
                if constexpr (kFullRows) {
                    a = load_unaligned_tile(
                        codes + static_cast<size_t>(m) * code_stride + g * 128u + s * 16u + half * 8u);
                } else {
                    if (m < rows) {
                        a = load_unaligned_tile(
                            codes + static_cast<size_t>(m) * code_stride + g * 128u + s * 16u + half * 8u);
                    } else { a[0] = 0; a[1] = 0; }
                }
                #pragma unroll
                for (uint32_t nt = 0; nt < NT; ++nt)
                    acc[mt][nt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, a, true, b[nt], acc[mt][nt], false);
            }
        }

        #pragma unroll
        for (uint32_t mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t m = m0 + mt * kWaveRows + half * 8u + i;
                const float scale = (kFullRows || m < rows)
                    ? scales[static_cast<size_t>(m) * scale_stride_floats + g]
                    : 0.0f;
                #pragma unroll
                for (uint32_t nt = 0; nt < NT; ++nt)
                    accum[mt][nt][i] = fmaf(static_cast<float>(acc[mt][nt][i]), scale, accum[mt][nt][i]);
            }
        }
    }

    #pragma unroll
    for (uint32_t mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t m = m0 + mt * kWaveRows + half * 8u + i;
            if (!kFullRows && m >= rows) continue;
            #pragma unroll
            for (uint32_t nt = 0; nt < NT; ++nt)
                yprime[static_cast<size_t>(m) * n + n_base + nt * 16u + col] =
                    accum[mt][nt][i] * ::shelf::quantization::exl3::kExl3Int8GridStep;
        }
    }
}

template <uint32_t MT, uint32_t NT, uint32_t WM, uint32_t kSwizzle>
hipError_t launch_tiles(const int8_t* codes, const float* scales, uint32_t code_stride,
                        uint32_t scale_stride_bytes, const int8_t* weights, float* yprime,
                        uint32_t rows, uint32_t n, uint32_t k, hipStream_t stream, uint32_t splits) {
    constexpr uint32_t kRowsPerCta = WM * MT * kWaveRows;
    constexpr uint32_t kOutPerCta = (kWaves / WM) * NT * 16u;
    const uint32_t full = rows / kRowsPerCta;
    const uint32_t tail = rows - full * kRowsPerCta;
    const uint32_t split_groups = k / 128u / splits;
    if (full != 0u) {
        const bool swizzled = (kSwizzle > 1u) && ((full % kSwizzle) == 0u);
        if (swizzled) {
            exl3_mul24_prefill_wmma_kernel<MT, NT, WM, true, kSwizzle>
                <<<dim3(n / kOutPerCta, full, splits), kWaves * 32u, 0, stream>>>(
                    codes, scales, code_stride, scale_stride_bytes / 4u, weights, yprime, 0u, rows, n, k,
                    split_groups);
        } else {
            exl3_mul24_prefill_wmma_kernel<MT, NT, WM, true, 1u>
                <<<dim3(n / kOutPerCta, full, splits), kWaves * 32u, 0, stream>>>(
                    codes, scales, code_stride, scale_stride_bytes / 4u, weights, yprime, 0u, rows, n, k,
                    split_groups);
        }
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) return e;
    }
    if (tail != 0u) {
        constexpr uint32_t kTailMT = MT > 2u ? 2u : MT;
        constexpr uint32_t kTailRowsPerCta = WM * kTailMT * kWaveRows;
        const uint32_t tail_blocks = (tail + kTailRowsPerCta - 1u) / kTailRowsPerCta;
        exl3_mul24_prefill_wmma_kernel<kTailMT, NT, WM, false, 1u>
            <<<dim3(n / kOutPerCta, tail_blocks, splits), kWaves * 32u, 0, stream>>>(
                codes, scales, code_stride, scale_stride_bytes / 4u, weights, yprime,
                full * kRowsPerCta, rows, n, k, split_groups);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) return e;
    }
    return hipSuccess;
}
}

hipError_t shelf_hy4_prefill_wmma(
    const int8_t* codes, const float* scales,
    uint32_t code_stride, uint32_t scale_stride_bytes,
    const int8_t* dense_weights, float* yprime,
    uint32_t rows, uint32_t n, uint32_t k, hipStream_t stream, uint32_t splits) {
    if (rows == 0u) return hipSuccess;
    if (n == 0u || k == 0u || splits == 0u || splits > 65535u || (k / 128u) % splits != 0u || !codes || !scales || !dense_weights || !yprime ||
        (n % 64u) != 0u || (k % 128u) != 0u ||
        (scale_stride_bytes % sizeof(float)) != 0u ||
        code_stride < k || scale_stride_bytes < (k / 128u) * sizeof(float))
        return hipErrorInvalidValue;
    constexpr uint32_t kMT = 2u;
    constexpr uint32_t kNT = 2u;
    constexpr uint32_t kWm = 4u;
    constexpr uint32_t kSwizzle = 8u;
    const bool aligned16 = ((code_stride & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(codes) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(yprime) & 15u) == 0u);
    if (aligned16 && (reinterpret_cast<uintptr_t>(dense_weights) & 7u) == 0u && rows >= 256u && (n % 128u) == 0u)
        return launch_tiles_lds<4u, 2u, 2u, kSwizzle>(codes, scales, code_stride, scale_stride_bytes, dense_weights,
                                                      yprime, rows, n, k, stream, splits);
    if (rows >= 256u && (n % 128u) == 0u)
        return launch_tiles<2u, 4u, kWm, kSwizzle>(codes, scales, code_stride, scale_stride_bytes, dense_weights,
                                                   yprime, rows, n, k, stream, splits);
    return launch_tiles<kMT, kNT, kWm, kSwizzle>(codes, scales, code_stride, scale_stride_bytes, dense_weights,
                                                 yprime, rows, n, k, stream, splits);
}
