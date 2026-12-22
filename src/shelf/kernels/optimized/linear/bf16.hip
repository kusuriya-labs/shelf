#include <shelf/kernels/optimized/linear/bf16.h>
#include <shelf/components/gpu_mcu/infrastructure/launch_recorder.h>
#include <shelf/kernels/fused/detail/bf16_exact_rows_device.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <shelf/core/memory/types.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstddef>

namespace shelf::kernel {
#if defined(SHELF_GPU_MCU_HSACO)
namespace m5_bf16_hsaco {
#endif

extern "C" __global__ __launch_bounds__(256)
void shelf_gemm_bf16_exact_rows_1(Bf16GemmExactRowsArgs args);

#if !defined(SHELF_GPU_MCU_HSACO)
namespace {
#endif

using detail::short8_t;
using detail::short2_t;
using detail::gemm_bf16_exact_rows_body;
using float8_t = float __attribute__((ext_vector_type(8)));

constexpr uint32_t kTileOut = 16u;
constexpr uint32_t kTileRow = 16u;
constexpr uint32_t kWideRowTiles = 4u;
constexpr uint32_t kWideOutTiles = 4u;
constexpr uint32_t kThreadsPerBlock = 32u;

constexpr uint32_t kSplitWarps = 8u;
constexpr uint32_t kSplitThreadsPerBlock = 32u * kSplitWarps;

constexpr uint32_t kExactRowsThreads = 256u;
static_assert(kExactRowsThreads == kBf16GemmExactRowsThreads);
static_assert(kTileOut == kBf16WmmaOutTile);
static_assert(kTileRow == kBf16WmmaRowTile);
static_assert(kWideRowTiles == kBf16WmmaWideRowTiles);
static_assert(kWideOutTiles == kBf16WmmaWideOutTiles);
static_assert(kThreadsPerBlock == kBf16WmmaThreads);
static_assert(kSplitThreadsPerBlock == kBf16SplitKWmmaThreads);

__device__ __forceinline__ uint64_t load_bf16x4_masked(
    const shelf::bf16_t* base, uint32_t start_k, uint32_t logical_k) {
    const shelf::bf16_t* p = base + start_k;
    if (start_k + 3u < logical_k && (reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
        return *reinterpret_cast<const uint64_t*>(p);
    }
    uint64_t out = 0;
    #pragma unroll
    for (uint32_t q = 0; q < 4u; ++q) {
        const uint32_t kk = start_k + q;
        const uint16_t bits = (kk < logical_k) ? p[q].data : 0u;
        out |= static_cast<uint64_t>(bits) << (16u * q);
    }
    return out;
}

__device__ __forceinline__ short8_t assemble_short8(uint64_t lo, uint64_t hi) {
    short8_t v = {};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        v[q] = static_cast<short>((lo >> (16u * q)) & 0xFFFFu);
        v[q + 4] = static_cast<short>((hi >> (16u * q)) & 0xFFFFu);
    }
    return v;
}

using detail::bf16_f32;

__device__ __forceinline__ short8_t wide_load_a(
    const shelf::bf16_t* wrow, uint32_t ks, bool out_valid, uint32_t k, uint32_t k_half) {
    uint64_t a0 = 0, a1 = 0;
    if (out_valid) {
        a0 = load_bf16x4_masked(wrow, ks + k_half * 4u, k);
        a1 = load_bf16x4_masked(wrow, ks + 8u + k_half * 4u, k);
    }
    return assemble_short8(a0, a1);
}

template <uint32_t kRowTiles, uint32_t kOutTiles, uint32_t kAccRowTiles = kRowTiles>
__device__ __forceinline__ void gemm_bf16_wmma_ktiles(
    const shelf::bf16_t* const* wrow,
    const shelf::bf16_t* const* xrow,
    const bool* row_valid,
    const bool* out_valid,
    float8_t* acc,
    uint32_t k_tiles,
    uint32_t k,
    uint32_t k_half) {
    static_assert(kAccRowTiles >= kRowTiles, "bf16 wmma accumulator row stride must cover active tiles");
    for (uint32_t kb = 0; kb < k_tiles; ++kb) {
        const uint32_t ks = kb * 16u;
        short8_t a[kOutTiles];
        #pragma unroll
        for (uint32_t ot = 0; ot < kOutTiles; ++ot)
            a[ot] = wide_load_a(wrow[ot], ks, out_valid[ot], k, k_half);
        #pragma unroll
        for (uint32_t rt = 0; rt < kRowTiles; ++rt) {
            uint64_t b0 = 0, b1 = 0;
            if (row_valid[rt]) {
                b0 = load_bf16x4_masked(xrow[rt], ks + k_half * 4u, k);
                b1 = load_bf16x4_masked(xrow[rt], ks + 8u + k_half * 4u, k);
            }
            const short8_t b = assemble_short8(b0, b1);
            #pragma unroll
            for (uint32_t ot = 0; ot < kOutTiles; ++ot)
                acc[ot * kAccRowTiles + rt] =
                    __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        a[ot], b, acc[ot * kAccRowTiles + rt]);
        }
    }
}

template <uint32_t kRowTiles, uint32_t kOutTiles>
__device__ __forceinline__ void bf16_wmma_body(
    const shelf::bf16_t* __restrict__ weight,
    const shelf::bf16_t* __restrict__ input,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t rows,
    const uint32_t out_features,
    const uint32_t k,
    const uint32_t input_row_stride,
    const uint32_t output_row_stride) {
    static_assert(kRowTiles >= 1u, "bf16 wmma row tiles must be positive");
    static_assert(kOutTiles >= 1u, "bf16 wmma output tiles must be positive");

    const uint32_t lane = threadIdx.x;
    const uint32_t lane_low4 = lane & 15u;
    const uint32_t k_half = lane >> 4;

    const uint32_t out_start = blockIdx.x * (kTileOut * kOutTiles);
    const uint32_t row_start = blockIdx.y * (kRowTiles * kTileRow);

    if (out_start >= out_features || row_start >= rows)
        return;

    const shelf::bf16_t* wrow[kOutTiles];
    bool out_valid[kOutTiles];
    float8_t acc[kOutTiles][kRowTiles];
    #pragma unroll
    for (uint32_t ot = 0; ot < kOutTiles; ++ot) {
        const uint32_t a_row = out_start + ot * kTileOut + lane_low4;
        out_valid[ot] = a_row < out_features;
        wrow[ot] = weight + static_cast<size_t>(a_row) * k;
        #pragma unroll
        for (uint32_t rt = 0; rt < kRowTiles; ++rt)
            acc[ot][rt] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const shelf::bf16_t* xrow[kRowTiles];
    bool row_valid[kRowTiles];
    #pragma unroll
    for (uint32_t rt = 0; rt < kRowTiles; ++rt) {
        const uint32_t b_col = row_start + rt * kTileRow + lane_low4;
        row_valid[rt] = b_col < rows;
        xrow[rt] = input + static_cast<size_t>(b_col) * input_row_stride;
    }

    const uint32_t k_tiles = (k + 15u) >> 4;
    if constexpr (kRowTiles == 1u) {
        gemm_bf16_wmma_ktiles<1u, kOutTiles>(wrow, xrow, row_valid, out_valid, &acc[0][0],
                                             k_tiles, k, k_half);
    } else {
        const uint32_t active = (rows - row_start + kTileRow - 1u) / kTileRow;
        switch (active) {
        case 1u:
            gemm_bf16_wmma_ktiles<1u, kOutTiles, kRowTiles>(wrow, xrow, row_valid, out_valid,
                                                            &acc[0][0], k_tiles, k, k_half);
            break;
        case 2u:
            if constexpr (kRowTiles >= 2u)
                gemm_bf16_wmma_ktiles<2u, kOutTiles, kRowTiles>(wrow, xrow, row_valid, out_valid,
                                                                &acc[0][0], k_tiles, k, k_half);
            break;
        case 3u:
            if constexpr (kRowTiles >= 3u)
                gemm_bf16_wmma_ktiles<3u, kOutTiles, kRowTiles>(wrow, xrow, row_valid, out_valid,
                                                                &acc[0][0], k_tiles, k, k_half);
            break;
        default:
            gemm_bf16_wmma_ktiles<kRowTiles, kOutTiles>(wrow, xrow, row_valid, out_valid,
                                                        &acc[0][0], k_tiles, k, k_half);
            break;
        }
    }

    #pragma unroll
    for (uint32_t ot = 0; ot < kOutTiles; ++ot) {
        if (out_start + ot * kTileOut >= out_features) continue;
        #pragma unroll
        for (uint32_t rt = 0; rt < kRowTiles; ++rt) {
            if (row_start + rt * kTileRow >= rows) continue;
            const uint32_t r = row_start + rt * kTileRow + lane_low4;
            if (r >= rows) continue;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t o = out_start + ot * kTileOut + 8u * (lane >> 4) +
                                   static_cast<uint32_t>(j);
                if (o >= out_features) continue;
                const size_t out_idx = static_cast<size_t>(r) * output_row_stride + o;
                if (output_dtype == static_cast<uint32_t>(Bf16GemmOutputDType::BF16)) {
                    static_cast<shelf::bf16_t*>(output)[out_idx] =
                        shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(acc[ot][rt][j]))};
                } else {
                    static_cast<float*>(output)[out_idx] = acc[ot][rt][j];
                }
            }
        }
    }
}

template <uint32_t kRowTiles, uint32_t kOutTiles>
__global__ void __launch_bounds__(kThreadsPerBlock) gemm_bf16_wmma_kernel(
    const shelf::bf16_t* __restrict__ weight,
    const shelf::bf16_t* __restrict__ input,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t rows,
    const uint32_t out_features,
    const uint32_t k,
    const uint32_t input_row_stride,
    const uint32_t output_row_stride) {
    bf16_wmma_body<kRowTiles, kOutTiles>(weight, input, output, output_dtype, rows,
                                         out_features, k, input_row_stride,
                                         output_row_stride);
}

__device__ __forceinline__ void bf16_splitk_wmma_body(
    const shelf::bf16_t* __restrict__ weight,
    const shelf::bf16_t* __restrict__ input,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t rows,
    const uint32_t out_features,
    const uint32_t k,
    const uint32_t input_row_stride,
    const uint32_t output_row_stride) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane_low4 = lane & 15u;
    const uint32_t k_half = lane >> 4;

    const uint32_t out_start = blockIdx.x * kTileOut;
    const uint32_t row_start = blockIdx.y * kTileRow;

    if (out_start >= out_features || row_start >= rows)
        return;

    const uint32_t a_row = out_start + lane_low4;
    const uint32_t b_col = row_start + lane_low4;
    const bool out_valid = a_row < out_features;
    const bool row_valid = b_col < rows;

    const shelf::bf16_t* wrow = weight + static_cast<size_t>(a_row) * k;
    const shelf::bf16_t* xrow = input + static_cast<size_t>(b_col) * input_row_stride;

    float8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t k_tiles = (k + 15u) >> 4;
    const uint32_t kb_begin = (k_tiles * warp) / kSplitWarps;
    const uint32_t kb_end = (k_tiles * (warp + 1u)) / kSplitWarps;
    for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
        const uint32_t ks = kb * 16u;
        uint64_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
        if (out_valid) {
            a0 = load_bf16x4_masked(wrow, ks + k_half * 4u, k);
            a1 = load_bf16x4_masked(wrow, ks + 8u + k_half * 4u, k);
        }
        if (row_valid) {
            b0 = load_bf16x4_masked(xrow, ks + k_half * 4u, k);
            b1 = load_bf16x4_masked(xrow, ks + 8u + k_half * 4u, k);
        }
        const short8_t a = assemble_short8(a0, a1);
        const short8_t b = assemble_short8(b0, b1);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
    }

    __shared__ float red[kSplitWarps][8][32];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        red[warp][j][lane] = acc[j];
    detail::lds_barrier();

    if (warp == 0u) {
        float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t w = 0; w < kSplitWarps; ++w) {
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                s[j] += red[w][j][lane];
        }
        const uint32_t r = row_start + lane_low4;
        if (r < rows) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t o = out_start + 8u * (lane >> 4) + static_cast<uint32_t>(j);
                if (o >= out_features)
                    continue;
                const size_t out_idx = static_cast<size_t>(r) * output_row_stride + o;
                if (output_dtype == static_cast<uint32_t>(Bf16GemmOutputDType::BF16)) {
                    static_cast<shelf::bf16_t*>(output)[out_idx] =
                        shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(s[j]))};
                } else {
                    static_cast<float*>(output)[out_idx] = s[j];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(kSplitThreadsPerBlock) gemm_bf16_splitk_wmma_kernel(
    const shelf::bf16_t* __restrict__ weight,
    const shelf::bf16_t* __restrict__ input,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t rows,
    const uint32_t out_features,
    const uint32_t k,
    const uint32_t input_row_stride,
    const uint32_t output_row_stride) {
    bf16_splitk_wmma_body(weight, input, output, output_dtype, rows,
                          out_features, k, input_row_stride, output_row_stride);
}

using uint4_t = uint32_t __attribute__((ext_vector_type(4)));

template <uint32_t kRowTiles, uint32_t kOutTiles, uint32_t kWaves, uint32_t kParts>
__global__ void __launch_bounds__(32u * kWaves) gemm_bf16_wmma_smallm_kernel(
    const shelf::bf16_t* __restrict__ weight,
    const shelf::bf16_t* __restrict__ input,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t rows,
    const uint32_t out_features,
    const uint32_t k,
    const uint32_t input_row_stride,
    const uint32_t output_row_stride) {
    constexpr uint32_t kChunk = kBf16GemmSmallMKChunk;
    constexpr uint32_t kPairs = kOutTiles * kRowTiles;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane_low4 = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t out_base = blockIdx.x * (kTileOut * kOutTiles);

    const shelf::bf16_t* wrow[kOutTiles];
    #pragma unroll
    for (uint32_t ot = 0; ot < kOutTiles; ++ot) {
        const uint32_t o = out_base + ot * kTileOut + lane_low4;
        const uint32_t a_row = o < out_features ? o : out_features - 1u;
        wrow[ot] = weight + static_cast<size_t>(a_row) * k + k_half * 8u;
    }
    const shelf::bf16_t* xrow[kRowTiles];
    #pragma unroll
    for (uint32_t mt = 0; mt < kRowTiles; ++mt) {
        const uint32_t t = mt * kTileRow + lane_low4;
        const uint32_t b_col = t < rows ? t : rows - 1u;
        xrow[mt] = input + static_cast<size_t>(b_col) * input_row_stride + k_half * 8u;
    }

    constexpr uint32_t kRounds = kParts / kWaves;
    constexpr uint32_t kOwned = (kPairs + kWaves - 1u) / kWaves;
    const uint32_t chunks = k / kChunk;
    __shared__ float red[kWaves][kPairs][8][32];
    float s[kOwned][8];
    #pragma unroll
    for (uint32_t i = 0; i < kOwned; ++i) {
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j)
            s[i][j] = 0.0f;
    }

    #pragma unroll 1
    for (uint32_t r = 0; r < kRounds; ++r) {
        float8_t acc[kOutTiles][kRowTiles];
        #pragma unroll
        for (uint32_t ot = 0; ot < kOutTiles; ++ot) {
            #pragma unroll
            for (uint32_t mt = 0; mt < kRowTiles; ++mt)
                acc[ot][mt] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
        const uint32_t part = r * kWaves + wave;
        const uint32_t c_begin = (chunks * part) / kParts;
        const uint32_t c_end = (chunks * (part + 1u)) / kParts;
        for (uint32_t c = c_begin; c < c_end; ++c) {
            const uint32_t ks = c * kChunk;
            uint4_t w[kOutTiles][4];
            uint4_t x[kRowTiles][4];
            #pragma unroll
            for (uint32_t ot = 0; ot < kOutTiles; ++ot) {
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j)
                    w[ot][j] = *reinterpret_cast<const uint4_t*>(wrow[ot] + ks + j * 16u);
            }
            #pragma unroll
            for (uint32_t mt = 0; mt < kRowTiles; ++mt) {
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j)
                    x[mt][j] = *reinterpret_cast<const uint4_t*>(xrow[mt] + ks + j * 16u);
            }
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                #pragma unroll
                for (uint32_t mt = 0; mt < kRowTiles; ++mt) {
                    const short8_t b = __builtin_bit_cast(short8_t, x[mt][j]);
                    #pragma unroll
                    for (uint32_t ot = 0; ot < kOutTiles; ++ot)
                        acc[ot][mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                            __builtin_bit_cast(short8_t, w[ot][j]), b, acc[ot][mt]);
                }
            }
        }

        #pragma unroll
        for (uint32_t ot = 0; ot < kOutTiles; ++ot) {
            #pragma unroll
            for (uint32_t mt = 0; mt < kRowTiles; ++mt) {
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j)
                    red[wave][ot * kRowTiles + mt][j][lane] = acc[ot][mt][j];
            }
        }
        detail::lds_barrier();
        #pragma unroll
        for (uint32_t i = 0; i < kOwned; ++i) {
            const uint32_t p = i * kWaves + wave;
            if (kPairs % kWaves != 0u && p >= kPairs)
                continue;
            #pragma unroll
            for (uint32_t w = 0; w < kWaves; ++w) {
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j)
                    s[i][j] += red[w][p][j][lane];
            }
        }
        if (r + 1u < kRounds)
            detail::lds_barrier();
    }

    #pragma unroll
    for (uint32_t i = 0; i < kOwned; ++i) {
        const uint32_t p = i * kWaves + wave;
        if (kPairs % kWaves != 0u && p >= kPairs)
            continue;
        const uint32_t ot = p / kRowTiles;
        const uint32_t mt = p % kRowTiles;
        const uint32_t t = mt * kTileRow + lane_low4;
        if (t >= rows)
            continue;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t o = out_base + ot * kTileOut + 8u * k_half + j;
            if (o >= out_features)
                continue;
            const size_t out_idx = static_cast<size_t>(t) * output_row_stride + o;
            if (output_dtype == static_cast<uint32_t>(Bf16GemmOutputDType::BF16)) {
                static_cast<shelf::bf16_t*>(output)[out_idx] =
                    shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(s[i][j]))};
            } else {
                static_cast<float*>(output)[out_idx] = s[i][j];
            }
        }
    }
}

template <uint32_t kRowTiles, uint32_t kOutTiles, uint32_t kWaves, uint32_t kParts>
hipError_t launch_smallm_variant(
    const shelf::bf16_t* weight, const shelf::bf16_t* input, void* output,
    Bf16GemmOutputDType output_dtype, uint32_t rows, uint32_t out_features, uint32_t k,
    uint32_t input_row_stride, uint32_t output_row_stride, hipStream_t stream) {
    if constexpr (kWaves * kOutTiles * kRowTiles > kBf16GemmSmallMMaxLdsTiles ||
                  (kRowTiles > kBf16GemmSmallMWideRowTiles && kOutTiles > 1u)) {
        return hipErrorNotSupported;
    } else {
        const dim3 grid((out_features + kTileOut * kOutTiles - 1u) / (kTileOut * kOutTiles), 1, 1);
        SHELF_M5_TRIPLE_LAUNCH(
            (gemm_bf16_wmma_smallm_kernel<kRowTiles, kOutTiles, kWaves, kParts>),
            grid, 32u * kWaves, 0, stream,
            weight, input, output, static_cast<uint32_t>(output_dtype), rows, out_features,
            k, input_row_stride, output_row_stride);
        return hipGetLastError();
    }
}

template <uint32_t kRowTiles, uint32_t kOutTiles>
hipError_t launch_smallm_waves(
    uint32_t waves, uint32_t parts, const shelf::bf16_t* weight, const shelf::bf16_t* input,
    void* output, Bf16GemmOutputDType output_dtype, uint32_t rows, uint32_t out_features,
    uint32_t k, uint32_t input_row_stride, uint32_t output_row_stride, hipStream_t stream) {
    if (waves == 4u && parts == 8u)
        return launch_smallm_variant<kRowTiles, kOutTiles, 4u, 8u>(
            weight, input, output, output_dtype, rows, out_features, k, input_row_stride,
            output_row_stride, stream);
    if (waves != parts)
        return hipErrorNotSupported;
    switch (waves) {
    case 1u:
        return launch_smallm_variant<kRowTiles, kOutTiles, 1u, 1u>(
            weight, input, output, output_dtype, rows, out_features, k, input_row_stride,
            output_row_stride, stream);
    case 2u:
        return launch_smallm_variant<kRowTiles, kOutTiles, 2u, 2u>(
            weight, input, output, output_dtype, rows, out_features, k, input_row_stride,
            output_row_stride, stream);
    case 4u:
        return launch_smallm_variant<kRowTiles, kOutTiles, 4u, 4u>(
            weight, input, output, output_dtype, rows, out_features, k, input_row_stride,
            output_row_stride, stream);
    case 8u:
        return launch_smallm_variant<kRowTiles, kOutTiles, 8u, 8u>(
            weight, input, output, output_dtype, rows, out_features, k, input_row_stride,
            output_row_stride, stream);
    default:
        return hipErrorNotSupported;
    }
}

template <uint32_t kRowTiles>
hipError_t launch_smallm_out_tiles(
    uint32_t out_tiles, uint32_t waves, uint32_t parts, const shelf::bf16_t* weight,
    const shelf::bf16_t* input, void* output, Bf16GemmOutputDType output_dtype, uint32_t rows,
    uint32_t out_features, uint32_t k, uint32_t input_row_stride, uint32_t output_row_stride,
    hipStream_t stream) {
    switch (out_tiles) {
    case 1u:
        return launch_smallm_waves<kRowTiles, 1u>(
            waves, parts, weight, input, output, output_dtype, rows, out_features, k,
            input_row_stride, output_row_stride, stream);
    case 2u:
        return launch_smallm_waves<kRowTiles, 2u>(
            waves, parts, weight, input, output, output_dtype, rows, out_features, k,
            input_row_stride, output_row_stride, stream);
    case 4u:
        return launch_smallm_waves<kRowTiles, 4u>(
            waves, parts, weight, input, output, output_dtype, rows, out_features, k,
            input_row_stride, output_row_stride, stream);
    default:
        return hipErrorNotSupported;
    }
}

hipError_t launch_gemm_bf16_wmma_smallm(
    const Bf16GemmConfig& config, const shelf::bf16_t* weight, const shelf::bf16_t* input,
    void* output, Bf16GemmOutputDType output_dtype, uint32_t rows, uint32_t out_features,
    uint32_t k, uint32_t input_row_stride, uint32_t output_row_stride, hipStream_t stream) {
    if (rows > kBf16GemmSmallMMaxRows || (k % kBf16GemmSmallMKChunk) != 0u ||
        (input_row_stride & 7u) != 0u ||
        ((reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(input)) & 15u) != 0u)
        return hipErrorNotSupported;
    const uint32_t row_tiles = (rows + kTileRow - 1u) / kTileRow;
    switch (row_tiles) {
    case 1u:
        return launch_smallm_out_tiles<1u>(
            config.out_tiles, config.k_waves, config.k_parts, weight, input, output, output_dtype, rows,
            out_features, k, input_row_stride, output_row_stride, stream);
    case 2u:
        return launch_smallm_out_tiles<2u>(
            config.out_tiles, config.k_waves, config.k_parts, weight, input, output, output_dtype, rows,
            out_features, k, input_row_stride, output_row_stride, stream);
    case 3u:
        return launch_smallm_out_tiles<3u>(
            config.out_tiles, config.k_waves, config.k_parts, weight, input, output, output_dtype, rows,
            out_features, k, input_row_stride, output_row_stride, stream);
    case 4u:
        return launch_smallm_out_tiles<4u>(
            config.out_tiles, config.k_waves, config.k_parts, weight, input, output, output_dtype, rows,
            out_features, k, input_row_stride, output_row_stride, stream);
    case 5u:
        return launch_smallm_out_tiles<5u>(
            config.out_tiles, config.k_waves, config.k_parts, weight, input, output, output_dtype, rows,
            out_features, k, input_row_stride, output_row_stride, stream);
    case 6u:
        return launch_smallm_out_tiles<6u>(
            config.out_tiles, config.k_waves, config.k_parts, weight, input, output, output_dtype, rows,
            out_features, k, input_row_stride, output_row_stride, stream);
    case 7u:
        return launch_smallm_out_tiles<7u>(
            config.out_tiles, config.k_waves, config.k_parts, weight, input, output, output_dtype, rows,
            out_features, k, input_row_stride, output_row_stride, stream);
    case 8u:
        return launch_smallm_out_tiles<8u>(
            config.out_tiles, config.k_waves, config.k_parts, weight, input, output, output_dtype, rows,
            out_features, k, input_row_stride, output_row_stride, stream);
    default:
        return hipErrorNotSupported;
    }
}

template <uint32_t kRows>
__device__ __forceinline__ void gemm_bf16_small_rows_body(
    const shelf::bf16_t* __restrict__ weight,
    const shelf::bf16_t* __restrict__ input,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t n,
    const uint32_t k,
    const uint32_t input_row_stride,
    const uint32_t output_row_stride) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t r = blockIdx.x;
    if (r >= n)
        return;

    const shelf::bf16_t* wrow = weight + static_cast<size_t>(r) * k;
    const shelf::bf16_t* xrow[kRows];
    #pragma unroll
    for (uint32_t m = 0; m < kRows; ++m)
        xrow[m] = input + static_cast<size_t>(m) * input_row_stride;

    float acc[kRows];
    #pragma unroll
    for (uint32_t m = 0; m < kRows; ++m)
        acc[m] = 0.0f;

    constexpr uint32_t kElementsPerIter = kExactRowsThreads * 8u;
    const uint32_t iters = (k + kElementsPerIter - 1u) / kElementsPerIter;
    for (uint32_t i = 0; i < iters; ++i) {
        const uint32_t off = i * kElementsPerIter + tid * 8u;
        const short8_t w = assemble_short8(load_bf16x4_masked(wrow, off, k),
                                           load_bf16x4_masked(wrow, off + 4u, k));
        #pragma unroll
        for (uint32_t m = 0; m < kRows; ++m) {
            const short8_t x = assemble_short8(load_bf16x4_masked(xrow[m], off, k),
                                               load_bf16x4_masked(xrow[m], off + 4u, k));
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j)
                acc[m] += bf16_f32(w[j]) * bf16_f32(x[j]);
        }
    }

    #pragma unroll
    for (uint32_t m = 0; m < kRows; ++m) {
        #pragma unroll
        for (uint32_t s = 16u; s > 0u; s >>= 1u)
            acc[m] += __shfl_down(acc[m], s, 32);
    }

    __shared__ float part[kRows][kExactRowsThreads / 32u];
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0; m < kRows; ++m)
            part[m][warp] = acc[m];
    }
    detail::lds_barrier();

    if (warp == 0u && lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0; m < kRows; ++m) {
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < kExactRowsThreads / 32u; ++w)
                sum += part[m][w];
            const size_t out_idx = static_cast<size_t>(m) * output_row_stride + r;
            if (output_dtype == static_cast<uint32_t>(Bf16GemmOutputDType::BF16)) {
                static_cast<shelf::bf16_t*>(output)[out_idx] =
                    shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(sum))};
            } else {
                static_cast<float*>(output)[out_idx] = sum;
            }
        }
    }
}

template <uint32_t kRows>
__global__ void __launch_bounds__(kExactRowsThreads) gemm_bf16_small_rows_kernel(
    const shelf::bf16_t* __restrict__ weight,
    const shelf::bf16_t* __restrict__ input,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t n,
    const uint32_t k,
    const uint32_t input_row_stride,
    const uint32_t output_row_stride) {
    gemm_bf16_small_rows_body<kRows>(weight, input, output, output_dtype, n, k,
                                     input_row_stride, output_row_stride);
}

template <uint32_t kRows>
__global__ void __launch_bounds__(kExactRowsThreads) gemm_bf16_exact_rows_kernel(
    const shelf::bf16_t* __restrict__ weight,
    const shelf::bf16_t* __restrict__ input,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t n,
    const uint32_t k,
    const uint32_t input_row_stride,
    const uint32_t output_row_stride) {
    gemm_bf16_exact_rows_body<kRows>(
        weight, input, output, output_dtype, n, k, input_row_stride,
        output_row_stride);
}

template <uint32_t kRows>
__global__ void __launch_bounds__(kExactRowsThreads) gemm_bf16_exact_rows_dot2_kernel(
    const shelf::bf16_t* __restrict__ weight,
    const shelf::bf16_t* __restrict__ input,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t n,
    const uint32_t k,
    const uint32_t input_row_stride,
    const uint32_t output_row_stride) {
    gemm_bf16_exact_rows_body<kRows, true>(
        weight, input, output, output_dtype, n, k, input_row_stride,
        output_row_stride);
}

#define PS_LAUNCH_EXACT_ROWS(R)                                                    \
    case R:                                                                        \
        SHELF_M5_TRIPLE_LAUNCH(                                                    \
            (gemm_bf16_exact_rows_kernel<R>), grid, kExactRowsThreads, 0, stream,  \
            weight, input, output, static_cast<uint32_t>(output_dtype),            \
            out_features, k, input_row_stride, output_row_stride);                 \
        break;

hipError_t launch_gemm_bf16_exact_rows_dot2(
    const bf16_t* weight,
    const bf16_t* input,
    void* output,
    Bf16GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k,
    uint32_t input_row_stride,
    uint32_t output_row_stride,
    hipStream_t stream);

hipError_t launch_gemm_bf16_exact_rows(
    const bf16_t* weight,
    const bf16_t* input,
    void* output,
    Bf16GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k,
    uint32_t input_row_stride,
    uint32_t output_row_stride,
    hipStream_t stream) {
    const uint32_t grid = bf16_exact_rows_grid_x(out_features);
    if (rows > kBf16GemmExactRowsKernelMax) {
        const size_t output_elem =
            output_dtype == Bf16GemmOutputDType::BF16 ? sizeof(shelf::bf16_t) : sizeof(float);
        for (uint32_t base = 0u; base < rows; base += kBf16GemmExactRowsKernelMax) {
            const uint32_t chunk =
                (rows - base) < kBf16GemmExactRowsKernelMax ? (rows - base)
                                                            : kBf16GemmExactRowsKernelMax;
            const hipError_t err = launch_gemm_bf16_exact_rows(
                weight, input + static_cast<size_t>(base) * input_row_stride,
                static_cast<char*>(output) +
                    static_cast<size_t>(base) * output_row_stride * output_elem,
                output_dtype, chunk, out_features, k, input_row_stride, output_row_stride,
                stream);
            if (err != hipSuccess) return err;
        }
        return hipGetLastError();
    }
    switch (rows) {
        case 1u: {
            Bf16GemmExactRowsArgs args{};
            args.weight = weight;
            args.input = input;
            args.output = output;
            args.output_dtype = static_cast<uint32_t>(output_dtype);
            args.n = out_features;
            args.k = k;
            args.input_row_stride = input_row_stride;
            args.output_row_stride = output_row_stride;
            SHELF_M5_TRIPLE_LAUNCH(shelf_gemm_bf16_exact_rows_1, grid, kExactRowsThreads, 0, stream, args);
            break;
        }
        PS_LAUNCH_EXACT_ROWS(2u)
        PS_LAUNCH_EXACT_ROWS(3u)
        PS_LAUNCH_EXACT_ROWS(4u)
        PS_LAUNCH_EXACT_ROWS(5u)
        PS_LAUNCH_EXACT_ROWS(6u)
        PS_LAUNCH_EXACT_ROWS(7u)
        PS_LAUNCH_EXACT_ROWS(8u)
        PS_LAUNCH_EXACT_ROWS(9u)
        PS_LAUNCH_EXACT_ROWS(10u)
        PS_LAUNCH_EXACT_ROWS(11u)
        PS_LAUNCH_EXACT_ROWS(12u)
        PS_LAUNCH_EXACT_ROWS(13u)
        PS_LAUNCH_EXACT_ROWS(14u)
        PS_LAUNCH_EXACT_ROWS(15u)
        PS_LAUNCH_EXACT_ROWS(16u)
        default:
            return hipErrorNotSupported;
    }
    return hipGetLastError();
}

#define PS_LAUNCH_EXACT_ROWS_DOT2(R)                                               \
    case R:                                                                        \
        SHELF_M5_TRIPLE_LAUNCH(                                                    \
            (gemm_bf16_exact_rows_dot2_kernel<R>), grid, kExactRowsThreads, 0, stream, \
            weight, input, output, static_cast<uint32_t>(output_dtype),            \
            out_features, k, input_row_stride, output_row_stride);                 \
        break;

hipError_t launch_gemm_bf16_exact_rows_dot2(
    const bf16_t* weight,
    const bf16_t* input,
    void* output,
    Bf16GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k,
    uint32_t input_row_stride,
    uint32_t output_row_stride,
    hipStream_t stream) {
    const uint32_t grid = bf16_exact_rows_grid_x(out_features);
    if (rows > kBf16GemmExactRowsKernelMax) {
        const size_t output_elem =
            output_dtype == Bf16GemmOutputDType::BF16 ? sizeof(shelf::bf16_t) : sizeof(float);
        for (uint32_t base = 0u; base < rows; base += kBf16GemmExactRowsKernelMax) {
            const uint32_t chunk =
                (rows - base) < kBf16GemmExactRowsKernelMax ? (rows - base)
                                                            : kBf16GemmExactRowsKernelMax;
            const bf16_t* chunk_input =
                input + static_cast<size_t>(base) * input_row_stride;
            char* chunk_output =
                static_cast<char*>(output) +
                static_cast<size_t>(base) * output_row_stride * output_elem;
            if (chunk == 1u) {
                const hipError_t err = launch_gemm_bf16_exact_rows(
                    weight, chunk_input, chunk_output, output_dtype, chunk, out_features, k,
                    input_row_stride, output_row_stride, stream);
                if (err != hipSuccess) return err;
                continue;
            }
            const hipError_t err = launch_gemm_bf16_exact_rows_dot2(
                weight, chunk_input, chunk_output, output_dtype, chunk, out_features, k,
                input_row_stride, output_row_stride, stream);
            if (err != hipSuccess) return err;
        }
        return hipGetLastError();
    }
    switch (rows) {
        PS_LAUNCH_EXACT_ROWS_DOT2(2u)
        PS_LAUNCH_EXACT_ROWS_DOT2(3u)
        PS_LAUNCH_EXACT_ROWS_DOT2(4u)
        PS_LAUNCH_EXACT_ROWS_DOT2(5u)
        PS_LAUNCH_EXACT_ROWS_DOT2(6u)
        PS_LAUNCH_EXACT_ROWS_DOT2(7u)
        PS_LAUNCH_EXACT_ROWS_DOT2(8u)
        PS_LAUNCH_EXACT_ROWS_DOT2(9u)
        PS_LAUNCH_EXACT_ROWS_DOT2(10u)
        PS_LAUNCH_EXACT_ROWS_DOT2(11u)
        PS_LAUNCH_EXACT_ROWS_DOT2(12u)
        PS_LAUNCH_EXACT_ROWS_DOT2(13u)
        PS_LAUNCH_EXACT_ROWS_DOT2(14u)
        PS_LAUNCH_EXACT_ROWS_DOT2(15u)
        PS_LAUNCH_EXACT_ROWS_DOT2(16u)
        default:
            return hipErrorNotSupported;
    }
    return hipGetLastError();
}


#undef PS_LAUNCH_EXACT_ROWS_DOT2
#undef PS_LAUNCH_EXACT_ROWS

#if !defined(SHELF_GPU_MCU_HSACO)
}
#endif


extern "C" __global__ __launch_bounds__(kExactRowsThreads)
void shelf_gemm_bf16_exact_rows_1(Bf16GemmExactRowsArgs args) {
    gemm_bf16_exact_rows_body<1>(
        static_cast<const bf16_t*>(args.weight),
        static_cast<const bf16_t*>(args.input), args.output, args.output_dtype,
        args.n, args.k, args.input_row_stride, args.output_row_stride);
}

#define PS_BF16_EXACT_ROWS_ENTRY(R)                                            \
    extern "C" __global__ __launch_bounds__(kExactRowsThreads)                 \
    void shelf_gemm_bf16_exact_rows_##R(                           \
        Bf16GemmExactRowsArgs args) {                                          \
        gemm_bf16_exact_rows_body<R>(                                          \
            static_cast<const bf16_t*>(args.weight),                           \
            static_cast<const bf16_t*>(args.input), args.output,               \
            args.output_dtype, args.n, args.k, args.input_row_stride,          \
            args.output_row_stride);                                           \
    }

PS_BF16_EXACT_ROWS_ENTRY(2)
PS_BF16_EXACT_ROWS_ENTRY(3)
PS_BF16_EXACT_ROWS_ENTRY(4)
PS_BF16_EXACT_ROWS_ENTRY(5)
PS_BF16_EXACT_ROWS_ENTRY(6)
PS_BF16_EXACT_ROWS_ENTRY(7)
PS_BF16_EXACT_ROWS_ENTRY(8)
PS_BF16_EXACT_ROWS_ENTRY(9)
PS_BF16_EXACT_ROWS_ENTRY(10)
PS_BF16_EXACT_ROWS_ENTRY(11)
PS_BF16_EXACT_ROWS_ENTRY(12)
PS_BF16_EXACT_ROWS_ENTRY(13)
PS_BF16_EXACT_ROWS_ENTRY(14)
PS_BF16_EXACT_ROWS_ENTRY(15)
PS_BF16_EXACT_ROWS_ENTRY(16)

#undef PS_BF16_EXACT_ROWS_ENTRY

extern "C" __global__ __launch_bounds__(kThreadsPerBlock)
void shelf_gemm_bf16_wmma(Bf16GemmWmmaArgs args) {
    bf16_wmma_body<1u, 1u>(
        static_cast<const shelf::bf16_t*>(args.weight),
        static_cast<const shelf::bf16_t*>(args.input), args.output,
        args.output_dtype, args.rows, args.out_features, args.k,
        args.input_row_stride, args.output_row_stride);
}

extern "C" __global__ __launch_bounds__(kThreadsPerBlock)
void shelf_gemm_bf16_wmma_wide(Bf16GemmWmmaArgs args) {
    bf16_wmma_body<kWideRowTiles, kWideOutTiles>(
        static_cast<const shelf::bf16_t*>(args.weight),
        static_cast<const shelf::bf16_t*>(args.input), args.output,
        args.output_dtype, args.rows, args.out_features, args.k,
        args.input_row_stride, args.output_row_stride);
}

extern "C" __global__ __launch_bounds__(kSplitThreadsPerBlock)
void shelf_gemm_bf16_splitk_wmma(Bf16GemmWmmaArgs args) {
    bf16_splitk_wmma_body(
        static_cast<const shelf::bf16_t*>(args.weight),
        static_cast<const shelf::bf16_t*>(args.input), args.output,
        args.output_dtype, args.rows, args.out_features, args.k,
        args.input_row_stride, args.output_row_stride);
}

hipError_t launch_gemm_bf16_small_rows(
    const shelf::bf16_t* weight,
    const shelf::bf16_t* input,
    void* output,
    Bf16GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k,
    uint32_t input_row_stride,
    uint32_t output_row_stride,
    hipStream_t stream) {
    const uint32_t grid = out_features;
    switch (rows) {
#define PS_LAUNCH_SMALL_ROWS(R)                                                \
    SHELF_M5_TRIPLE_LAUNCH(                                                    \
        (gemm_bf16_small_rows_kernel<R>), grid, kExactRowsThreads, 0, stream,  \
        weight, input, output, static_cast<uint32_t>(output_dtype),             \
        out_features, k, input_row_stride, output_row_stride);                  \
    return hipGetLastError()
    case 1u: PS_LAUNCH_SMALL_ROWS(1u);
    case 2u: PS_LAUNCH_SMALL_ROWS(2u);
    case 3u: PS_LAUNCH_SMALL_ROWS(3u);
    case 4u: PS_LAUNCH_SMALL_ROWS(4u);
    case 5u: PS_LAUNCH_SMALL_ROWS(5u);
    case 6u: PS_LAUNCH_SMALL_ROWS(6u);
    case 7u: PS_LAUNCH_SMALL_ROWS(7u);
    case 8u: PS_LAUNCH_SMALL_ROWS(8u);
    case 9u: PS_LAUNCH_SMALL_ROWS(9u);
    case 10u: PS_LAUNCH_SMALL_ROWS(10u);
    case 11u: PS_LAUNCH_SMALL_ROWS(11u);
    case 12u: PS_LAUNCH_SMALL_ROWS(12u);
    case 13u: PS_LAUNCH_SMALL_ROWS(13u);
    case 14u: PS_LAUNCH_SMALL_ROWS(14u);
    case 15u: PS_LAUNCH_SMALL_ROWS(15u);
    case 16u: PS_LAUNCH_SMALL_ROWS(16u);
    default: return hipErrorNotSupported;
    }
#undef PS_LAUNCH_SMALL_ROWS
}

hipError_t launch_gemm_bf16(
    const Bf16GemmConfig& config,
    const bf16_t* weight,
    const bf16_t* input,
    void* output,
    Bf16GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k,
    uint32_t input_row_stride,
    uint32_t output_row_stride,
    hipStream_t stream) {
    if (rows == 0 || out_features == 0 || k == 0)
        return hipSuccess;

    const uint32_t out_tiles = bf16_wmma_grid_x(out_features);

    switch (config.id) {
    case Bf16GemmConfigId::ExactRows: {
        if (config.exact_rows == 0u || config.exact_rows > kBf16GemmExactRowsMax ||
            config.exact_rows != rows)
            return hipErrorNotSupported;
        return launch_gemm_bf16_exact_rows(
            weight, input, output, output_dtype, config.exact_rows, out_features, k,
            input_row_stride, output_row_stride, stream);
    }
    case Bf16GemmConfigId::ExactRowsDot2: {
        if (config.exact_rows == 0u || config.exact_rows > kBf16GemmExactRowsMax ||
            config.exact_rows != rows)
            return hipErrorNotSupported;
        return launch_gemm_bf16_exact_rows_dot2(
            weight, input, output, output_dtype, config.exact_rows, out_features, k,
            input_row_stride, output_row_stride, stream);
    }
    case Bf16GemmConfigId::SmallRows: {
        if (config.exact_rows == 0u || config.exact_rows > kBf16GemmSmallRowsMax ||
            config.exact_rows != rows)
            return hipErrorNotSupported;
        return launch_gemm_bf16_small_rows(
            weight, input, output, output_dtype, config.exact_rows, out_features, k,
            input_row_stride, output_row_stride, stream);
    }
    case Bf16GemmConfigId::WmmaSmallM:
        return launch_gemm_bf16_wmma_smallm(
            config, weight, input, output, output_dtype, rows, out_features, k,
            input_row_stride, output_row_stride, stream);
    case Bf16GemmConfigId::WmmaKPartition: {
        const dim3 grid(out_tiles, bf16_wmma_grid_y(rows, 1u), 1);
        SHELF_M5_TRIPLE_LAUNCH(
            gemm_bf16_splitk_wmma_kernel, grid, kSplitThreadsPerBlock, 0, stream,
            weight, input, output,
            static_cast<uint32_t>(output_dtype), rows, out_features, k,
            input_row_stride, output_row_stride);
        return hipGetLastError();
    }
    case Bf16GemmConfigId::WmmaWide: {
        if (rows >= 512u) {
            const dim3 grid(bf16_wmma_grid_x_wide(out_features),
                            bf16_wmma_grid_y(rows, kWideRowTiles), 1);
            SHELF_M5_TRIPLE_LAUNCH(
                (gemm_bf16_wmma_kernel<kWideRowTiles, kWideOutTiles>),
                grid, kThreadsPerBlock, 0, stream,
                weight, input, output,
                static_cast<uint32_t>(output_dtype), rows, out_features, k,
                input_row_stride, output_row_stride);
        } else {
            const dim3 grid(bf16_wmma_grid_x(out_features),
                            bf16_wmma_grid_y(rows, kWideRowTiles), 1);
            SHELF_M5_TRIPLE_LAUNCH(
                (gemm_bf16_wmma_kernel<kWideRowTiles, 1u>),
                grid, kThreadsPerBlock, 0, stream,
                weight, input, output,
                static_cast<uint32_t>(output_dtype), rows, out_features, k,
                input_row_stride, output_row_stride);
        }
        return hipGetLastError();
    }
    case Bf16GemmConfigId::Wmma:
    default: {
        const dim3 grid(out_tiles, bf16_wmma_grid_y(rows, 1u), 1);
        SHELF_M5_TRIPLE_LAUNCH(
            (gemm_bf16_wmma_kernel<1u, 1u>), grid, kThreadsPerBlock, 0, stream,
            weight, input, output,
            static_cast<uint32_t>(output_dtype), rows, out_features, k,
            input_row_stride, output_row_stride);
        return hipGetLastError();
    }
    }
}

#if defined(SHELF_GPU_MCU_HSACO)
}
#endif
}  // namespace shelf::kernel
