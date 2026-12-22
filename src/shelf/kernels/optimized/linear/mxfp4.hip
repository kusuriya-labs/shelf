#include <shelf/kernels/optimized/linear/mxfp4.h>
#include <shelf/components/gpu_mcu/infrastructure/launch_recorder.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>
#include <shelf/core/memory/types.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstdint>

namespace shelf::kernel {
#if defined(SHELF_GPU_MCU_HSACO)
namespace m5_mxfp4_hsaco {
#endif

#if !defined(SHELF_GPU_MCU_HSACO)
namespace {
#endif

using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using float8_t = float __attribute__((ext_vector_type(8)));

constexpr uint32_t kTileOut = 16u;
constexpr uint32_t kTileRow = kMxfp4GemmRowTile;
constexpr uint32_t kThreadsPerBlock = 32u;

// One native weight block is 16 outputs x 32 K, packed 4-bit: 256 bytes where
// output row ol owns 16 contiguous bytes and byte b holds code[k = b] in the
// low nibble and code[k = 16 + b] in the high nibble.
constexpr uint32_t kGroupElements = 32u;
constexpr uint32_t kWeightBlockBytes = ::shelf::quantization::mxfp4::mxfp4_native_block_bytes;

static_assert(kMxfp4GemmRowTile == ::shelf::quantization::mxfp4::mxfp4_native_output_tile,
              "the GEMM row tile must match the native layout's output row block");
constexpr uint32_t kFragBlockBytes = 1024u;
constexpr uint32_t kFragLaneBytes = 32u;

#define MXFP4_ZERO8 \
    { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }

// The eight E2M1 magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} scaled by 2^-d and stored
// as packed E4M3 bytes (low word = indices 0-3, high word = 4-7). d is the
// distance from the row's reference exponent, so row 0 is the plain E2M1 value.
// The products are exact for d <= 8; from d >= 9 the E4M3 subnormal step rounds
// the .5 ties to nearest-even (matching the hardware conversion) and d >= 13 is
// zero. Measured on the Qwen3.8-27B MXFP4 checkpoint, 99.99996% of the scale
// blocks have d <= 8 and the maximum d is 10.
constexpr uint32_t kFoldMag[16][2] = {
    {0x3C383000u, 0x4C484440u}, {0x34302800u, 0x44403C38u},
    {0x2C282000u, 0x3C383430u}, {0x24201800u, 0x34302C28u},
    {0x1C181000u, 0x2C282420u}, {0x14100800u, 0x24201C18u},
    {0x0C080400u, 0x1C181410u}, {0x06040200u, 0x14100C08u},
    {0x03020100u, 0x0C080604u}, {0x02010000u, 0x06040302u},
    {0x01000000u, 0x03020201u}, {0x00000000u, 0x02010100u},
    {0x00000000u, 0x01000000u}, {0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u},
};

// E2M1 -> E4M3 expansion for four packed bytes (eight codes), with the magnitude
// table row for the fold distance already in hand. The native layout pairs code
// k with code k + 16 in one byte, so the low nibbles and the high nibbles of a
// dword become the two operand registers of one 16 K WMMA fragment with no byte
// spread. The E4M3 sign bit is bit 7 of the byte, so the code sign (bit 3) is
// shifted straight into the permuted magnitude.
__device__ __forceinline__ int32x2_t mxfp4_expand(uint32_t q4, uint32_t t0, uint32_t t1) {
    const uint32_t even = q4;
    const uint32_t odd = q4 >> 4u;
    const int32_t lo = static_cast<int32_t>(
        __builtin_amdgcn_perm(t1, t0, even & 0x07070707u) | ((even & 0x08080808u) << 4u));
    const int32_t hi = static_cast<int32_t>(
        __builtin_amdgcn_perm(t1, t0, odd & 0x07070707u) | ((odd & 0x08080808u) << 4u));
    return int32x2_t{lo, hi};
}

__device__ __forceinline__ void mxfp4_mag_lds(uint2* dst, const uint32_t tid) {
    if (tid < 16u)
        dst[tid] = make_uint2(kFoldMag[tid][0], kFoldMag[tid][1]);
}

// E8M0 is a biased power of two, so the scale is the f32 bit pattern with the
// exponent field set. The loader rejects byte 255 (the MX spec NaN); byte 0 is
// 2^-127, which is not representable as a normal f32 exponent and is emulated.
__device__ __forceinline__ float mxfp4_e8m0_f32(uint8_t byte) {
    const uint32_t bits = static_cast<uint32_t>(byte) << 23;
    return __uint_as_float(bits != 0u ? bits : 0x00400000u);
}

__device__ __forceinline__ void mxfp4_weight_pair(const uint8_t* wp, uint32_t t0, uint32_t t1,
                                                  int32x2_t& w0, int32x2_t& w1) {
    const uint64_t packed = *reinterpret_cast<const uint64_t*>(wp);
    const int32x2_t lo = mxfp4_expand(static_cast<uint32_t>(packed), t0, t1);
    const int32x2_t hi = mxfp4_expand(static_cast<uint32_t>(packed >> 32u), t0, t1);
    w0 = int32x2_t{lo[0], hi[0]};
    w1 = int32x2_t{lo[1], hi[1]};
}

// Fold distance of one (output row, K block) pair. weight_ref holds the row's
// maximum E8M0 byte, so d >= 0; the table clamps at its zero tail.
__device__ __forceinline__ uint32_t mxfp4_fold_d(int ref, int e8m0) {
    const int d = ref - e8m0;
    return d < 0 ? 0u : (d > 15 ? 15u : static_cast<uint32_t>(d));
}

// MB activation row tiles x 16 outputs per wave. With kFold the E8M0 exponent of
// every K block is folded into the E4M3 weight operand relative to the row's
// reference exponent, so the four 32 K blocks of one 128 K activation group
// share one accumulator and the group scale is applied once; with kFold false the
// block scale is applied per 32 K block, which is the accumulation order the
// correctness path uses.
// The activation plane is the row-reference folded form: the group E8M0 is already
// inside the E4M3 codes and activation_scales[row * stride + 0] is 2^ref, so the K
// loop carries no activation scale and the epilogue multiplies the row reference
// once. With kFold the per-block weight rescale disappears too and the WMMA
// fragments chain through K; without it each block keeps its own rescale.
template <int MB, bool kFold>
__global__ void __launch_bounds__(kThreadsPerBlock) gemm_mxfp4_w4a8_wmma_kernel(
    const uint8_t* __restrict__ weight_codes,
    const uint8_t* __restrict__ weight_scales,
    const uint8_t* __restrict__ weight_ref,
    const uint8_t* __restrict__ activation_codes,
    const float* __restrict__ activation_scales,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t rows,
    const uint32_t out_features,
    const uint32_t k_padded,
    const uint32_t weight_scale_stride,
    const uint32_t activation_code_stride,
    const uint32_t activation_scale_stride,
    const uint32_t output_row_stride) {
    const uint32_t tid = threadIdx.x;
    const uint32_t m_lane = tid & 15u;
    const uint32_t k_group = tid >> 4u;

    const uint32_t out_start = blockIdx.x * kTileOut;
    const uint32_t row_start = blockIdx.y * (MB * kTileRow);
    if (out_start >= out_features || row_start >= rows)
        return;

    const uint32_t nb = k_padded >> 5;
    const uint32_t ng = k_padded >> 7;
    const uint32_t as_row_floats = activation_scale_stride >> 2u;

    const bool out_valid = out_start + m_lane < out_features;
    const uint32_t o_self = out_start + m_lane;

    const uint8_t* wrow = weight_codes +
        static_cast<size_t>(o_self >> 4) * (static_cast<size_t>(nb) * kWeightBlockBytes) +
        static_cast<size_t>(o_self & 15u) * 16u + k_group * 8u;
    const uint8_t* wsrow = weight_scales + static_cast<size_t>(o_self) * weight_scale_stride;

    const uint8_t* arow[MB];
    #pragma unroll
    for (int t = 0; t < MB; ++t) {
        arow[t] = activation_codes +
            (static_cast<size_t>(row_start >> 4) + static_cast<uint32_t>(t)) *
                (static_cast<size_t>(activation_code_stride) * 16u) +
            static_cast<size_t>(tid) * kFragLaneBytes;
    }

    __shared__ uint2 mag_lds[16];
    int ref = 0;
    float epi = 1.0f;
    if constexpr (kFold) {
        mxfp4_mag_lds(mag_lds, tid);
        ref = out_valid ? static_cast<int>(weight_ref[o_self]) : 0;
        epi = mxfp4_e8m0_f32(static_cast<uint8_t>(ref));
        detail::lds_barrier();
    }

    float8_t acc[MB];
    #pragma unroll
    for (int t = 0; t < MB; ++t)
        acc[t] = float8_t MXFP4_ZERO8;

    const bool full_tile = (out_start + kTileOut <= out_features);

    auto run_k_loop = [&]<bool kGuarded, int kUnroll>() {
        #pragma unroll kUnroll
        for (uint32_t ag = 0; ag < ng; ++ag) {

            #pragma unroll
            for (uint32_t u = 0; u < 4u; ++u) {
                const uint32_t ib = ag * 4u + u;
                uint32_t t0 = kFoldMag[0][0];
                uint32_t t1 = kFoldMag[0][1];
                float ws = 0.0f;
                auto prep = [&]() {
                    if constexpr (kFold) {
                        const uint2 mg = mag_lds[mxfp4_fold_d(ref, wsrow[ib])];
                        t0 = mg.x;
                        t1 = mg.y;
                    } else {
                        ws = mxfp4_e8m0_f32(wsrow[ib]);
                    }
                };
                int32x2_t w0 = {};
                int32x2_t w1 = {};
                const uint32_t woff = static_cast<size_t>(ib) * kWeightBlockBytes;
                if constexpr (!kGuarded) {
                    prep();
                    mxfp4_weight_pair(wrow + woff, t0, t1, w0, w1);
                } else if (out_valid) {
                    prep();
                    mxfp4_weight_pair(wrow + woff, t0, t1, w0, w1);
                }
                const uint32_t aoff = (ib >> 1) * kFragBlockBytes + (ib & 1u) * 16u;
                #pragma unroll
                for (int t = 0; t < MB; ++t) {
                    const uint8_t* ap = arow[t] + aoff;
                    int32x2_t a0 = *reinterpret_cast<const int32x2_t*>(ap);
                    int32x2_t a1 = *reinterpret_cast<const int32x2_t*>(ap + 8u);
                    if constexpr (kFold) {
                        float8_t c = acc[t];
                        c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, w0, c);
                        acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, w1, c);
                        continue;
                    }
                    float8_t c = float8_t MXFP4_ZERO8;
                    c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, w0, c);
                    c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, w1, c);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[t][j] = __builtin_fmaf(c[j], ws, acc[t][j]);
                }
            }
        }
    };
    // The unfolded path keeps a separate product per 32-K block and rescales it,
    // which widens the live set. MB 2/4 then walk one K group at a time so the
    // row tiles stay inside the register budget; MB 1 has a single accumulator
    // and keeps the wider unroll.
    constexpr int kUnroll = kFold ? ((MB >= 4) ? 2 : 4) : (MB >= 2 ? 1 : 4);
    if (full_tile)
        run_k_loop.template operator()<false, kUnroll>();
    else
        run_k_loop.template operator()<true, kUnroll>();

    #pragma unroll
    for (int t = 0; t < MB; ++t) {
        if (!out_valid)
            continue;
        const uint32_t r_base = row_start + static_cast<uint32_t>(t) * kTileRow + 8u * k_group;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t r = r_base + static_cast<uint32_t>(j);
            if (r >= rows)
                continue;
            float v = acc[t][j];
            if constexpr (kFold)
                v *= epi;
            v *= activation_scales[static_cast<size_t>(r) * as_row_floats];
            const size_t out_idx = static_cast<size_t>(r) * output_row_stride + o_self;
            if (output_dtype == static_cast<uint32_t>(Mxfp4GemmOutputDType::BF16)) {
                static_cast<shelf::bf16_t*>(output)[out_idx] =
                    shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
            } else {
                static_cast<float*>(output)[out_idx] = v;
            }
        }
    }
}

template <int MB, int kSplit, bool kFold>
__global__ void __launch_bounds__(kThreadsPerBlock * kSplit) gemm_mxfp4_w4a8_splitk_kernel(
    const uint8_t* __restrict__ weight_codes,
    const uint8_t* __restrict__ weight_scales,
    const uint8_t* __restrict__ weight_ref,
    const uint8_t* __restrict__ activation_codes,
    const float* __restrict__ activation_scales,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t rows,
    const uint32_t out_features,
    const uint32_t k_padded,
    const uint32_t weight_scale_stride,
    const uint32_t activation_code_stride,
    const uint32_t activation_scale_stride,
    const uint32_t output_row_stride) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m_lane = lane & 15u;
    const uint32_t k_group = lane >> 4u;

    const uint32_t out_start = blockIdx.x * kTileOut;
    const uint32_t row_start = blockIdx.y * (MB * kTileRow);
    if (out_start >= out_features || row_start >= rows)
        return;

    const uint32_t nb = k_padded >> 5;
    const uint32_t as_row_floats = activation_scale_stride >> 2u;
    const bool out_valid = out_start + m_lane < out_features;
    const uint32_t o_self = out_start + m_lane;

    const uint8_t* wrow = weight_codes +
        static_cast<size_t>(o_self >> 4) * (static_cast<size_t>(nb) * kWeightBlockBytes) +
        static_cast<size_t>(o_self & 15u) * 16u + k_group * 8u;
    const uint8_t* wsrow = weight_scales + static_cast<size_t>(o_self) * weight_scale_stride;

    const uint8_t* arow[MB];
    #pragma unroll
    for (int t = 0; t < MB; ++t) {
        arow[t] = activation_codes +
            (static_cast<size_t>(row_start >> 4) + static_cast<size_t>(t)) *
                (static_cast<size_t>(activation_code_stride) * 16u) +
            static_cast<size_t>(lane) * kFragLaneBytes;
    }

    __shared__ uint2 mag_lds[16];
    int ref = 0;
    float epi = 1.0f;
    if constexpr (kFold) {
        mxfp4_mag_lds(mag_lds, lane);
        ref = out_valid ? static_cast<int>(weight_ref[o_self]) : 0;
        epi = mxfp4_e8m0_f32(static_cast<uint8_t>(ref));
        detail::lds_barrier();
    }

    float8_t acc[MB];
    #pragma unroll
    for (int t = 0; t < MB; ++t)
        acc[t] = float8_t MXFP4_ZERO8;

    const uint32_t ng = k_padded >> 7;
    const uint32_t ag_start = (ng * warp) / static_cast<uint32_t>(kSplit);
    const uint32_t ag_stop = (ng * (warp + 1u)) / static_cast<uint32_t>(kSplit);

    for (uint32_t ag = ag_start; ag < ag_stop; ++ag) {
        #pragma unroll
        for (uint32_t u = 0; u < 4u; ++u) {
            const uint32_t ib = ag * 4u + u;
            if (ib >= nb)
                break;
            uint32_t t0 = kFoldMag[0][0];
            uint32_t t1 = kFoldMag[0][1];
            float ws = 0.0f;
            if (out_valid) {
                if constexpr (kFold) {
                    const uint2 mg = mag_lds[mxfp4_fold_d(ref, wsrow[ib])];
                    t0 = mg.x;
                    t1 = mg.y;
                } else {
                    ws = mxfp4_e8m0_f32(wsrow[ib]);
                }
            }
            int32x2_t w0 = {};
            int32x2_t w1 = {};
            if (out_valid)
                mxfp4_weight_pair(wrow + static_cast<size_t>(ib) * kWeightBlockBytes,
                                  t0, t1, w0, w1);
            const uint32_t aoff = (ib >> 1) * kFragBlockBytes + (ib & 1u) * 16u;
            #pragma unroll
            for (int t = 0; t < MB; ++t) {
                int32x2_t a0 = {};
                int32x2_t a1 = {};
                if ((row_start + static_cast<uint32_t>(t) * kTileRow + m_lane) < rows) {
                    const uint8_t* ap = arow[t] + aoff;
                    a0 = *reinterpret_cast<const int32x2_t*>(ap);
                    a1 = *reinterpret_cast<const int32x2_t*>(ap + 8u);
                }
                if constexpr (kFold) {
                    float8_t c = acc[t];
                    c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, w0, c);
                    acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, w1, c);
                    continue;
                }
                float8_t c = float8_t MXFP4_ZERO8;
                c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, w0, c);
                c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, w1, c);
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[t][j] = __builtin_fmaf(c[j], ws, acc[t][j]);
            }
        }
    }

    __shared__ float red[kSplit][MB][8][32];
    #pragma unroll
    for (int t = 0; t < MB; ++t) {
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            red[warp][t][j][lane] = acc[t][j];
    }
    detail::lds_barrier();

    if (warp != 0u)
        return;

    #pragma unroll
    for (int t = 0; t < MB; ++t) {
        float s[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            s[j] = 0.0f;
        #pragma unroll
        for (int w = 0; w < kSplit; ++w) {
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                s[j] += red[w][t][j][lane];
        }
        if (!out_valid)
            continue;
        const uint32_t r_base = row_start + static_cast<uint32_t>(t) * kTileRow + 8u * k_group;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t r = r_base + static_cast<uint32_t>(j);
            if (r >= rows)
                continue;
            float v = s[j];
            if constexpr (kFold)
                v *= epi;
            v *= activation_scales[static_cast<size_t>(r) * as_row_floats];
            const size_t out_idx = static_cast<size_t>(r) * output_row_stride + o_self;
            if (output_dtype == static_cast<uint32_t>(Mxfp4GemmOutputDType::BF16)) {
                static_cast<shelf::bf16_t*>(output)[out_idx] =
                    shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
            } else {
                static_cast<float*>(output)[out_idx] = v;
            }
        }
    }
}

constexpr uint32_t kGemvWarps = 8u;
constexpr uint32_t kGemvThreads = 32u * kGemvWarps;
constexpr uint32_t kGemvOutPerWarp = 32u;
constexpr uint32_t kGemvSecondHalfBytes = 16u * 32u;

// Decode GEMV: one lane owns one output row and keeps one accumulator per
// activation row, so the weight row is streamed once for every activation row.
// A 32-K native block is one 16-byte load whose eight nibble pairs expand to the
// four E4M3 operand words of the FP8 dot4 unit. The matching activation fragment
// of an activation row is its 16 bytes in the row's lane slot plus the 16 bytes
// of the slot 16 rows below, so every lane of the warp reads the same 32 bytes
// and the load broadcasts. K is divided across the warps of the block and
// reduced through LDS in warp order, so the launch still fills the device on
// narrow output widths where one wave per 16 outputs leaves the grid empty.
template <uint32_t kRows, bool kExact, bool kFold>
__global__ __launch_bounds__(kGemvThreads) void gemv_mxfp4_w4a8_kernel(
    const uint8_t* __restrict__ weight_codes,
    const uint8_t* __restrict__ weight_scales,
    const uint8_t* __restrict__ weight_ref,
    const uint8_t* __restrict__ activation_codes,
    const float* __restrict__ activation_scales,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t rows,
    const uint32_t out_features,
    const uint32_t k_padded,
    const uint32_t weight_scale_stride,
    const uint32_t activation_code_stride,
    const uint32_t activation_scale_stride,
    const uint32_t output_row_stride) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nb = k_padded >> 5;
    const uint32_t ng = k_padded >> 7;
    const uint32_t as_row_floats = activation_scale_stride >> 2u;

    const uint32_t o_raw = blockIdx.x * kGemvOutPerWarp + lane;
    const uint32_t o = o_raw < out_features ? o_raw : out_features - 1u;

    const uint8_t* wrow = weight_codes +
        static_cast<size_t>(o >> 4) * (static_cast<size_t>(nb) * kWeightBlockBytes) +
        static_cast<size_t>(o & 15u) * 16u;
    const uint8_t* wsrow = weight_scales + static_cast<size_t>(o) * weight_scale_stride;

    const uint8_t* arow[kRows];
    #pragma unroll
    for (uint32_t t = 0u; t < kRows; ++t)
        arow[t] = activation_codes +
            static_cast<size_t>(t >> 4u) * (static_cast<size_t>(activation_code_stride) * 16u) +
            static_cast<size_t>(t & 15u) * kFragLaneBytes;

    __shared__ uint2 mag_lds[16];
    int ref = 0;
    float epi = 1.0f;
    if constexpr (kFold) {
        mxfp4_mag_lds(mag_lds, tid);
        ref = static_cast<int>(weight_ref[o]);
        epi = mxfp4_e8m0_f32(static_cast<uint8_t>(ref));
        detail::lds_barrier();
    }

    float acc[kRows];
    #pragma unroll
    for (uint32_t t = 0u; t < kRows; ++t) acc[t] = 0.0f;

    const uint32_t ag_start = (ng * warp) / kGemvWarps;
    const uint32_t ag_stop = (ng * (warp + 1u)) / kGemvWarps;

    for (uint32_t ag = ag_start; ag < ag_stop; ++ag) {
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t ib = ag * 4u + u;
            uint32_t t0 = kFoldMag[0][0];
            uint32_t t1 = kFoldMag[0][1];
            float ws = 0.0f;
            if constexpr (kFold) {
                const uint2 mg = mag_lds[mxfp4_fold_d(ref, wsrow[ib])];
                t0 = mg.x;
                t1 = mg.y;
            } else {
                ws = mxfp4_e8m0_f32(wsrow[ib]);
            }

            const uint4 w = *reinterpret_cast<const uint4*>(
                wrow + static_cast<size_t>(ib) * kWeightBlockBytes);
            const int32x2_t e0 = mxfp4_expand(w.x, t0, t1);
            const int32x2_t e1 = mxfp4_expand(w.y, t0, t1);
            const int32x2_t e2 = mxfp4_expand(w.z, t0, t1);
            const int32x2_t e3 = mxfp4_expand(w.w, t0, t1);

            const uint32_t aoff = (ib >> 1) * kFragBlockBytes + (ib & 1u) * 16u;
            #pragma unroll
            for (uint32_t t = 0u; t < kRows; ++t) {
                const uint8_t* ap = arow[t] + aoff;
                const uint4 a = *reinterpret_cast<const uint4*>(ap);
                const uint4 b = *reinterpret_cast<const uint4*>(ap + kGemvSecondHalfBytes);
                float p0 = 0.0f;
                float p1 = 0.0f;
                p0 = __builtin_amdgcn_dot4_f32_fp8_fp8(
                    static_cast<uint32_t>(e0[0]), a.x, p0);
                p1 = __builtin_amdgcn_dot4_f32_fp8_fp8(
                    static_cast<uint32_t>(e1[0]), a.y, p1);
                p0 = __builtin_amdgcn_dot4_f32_fp8_fp8(
                    static_cast<uint32_t>(e2[0]), b.x, p0);
                p1 = __builtin_amdgcn_dot4_f32_fp8_fp8(
                    static_cast<uint32_t>(e3[0]), b.y, p1);
                p0 = __builtin_amdgcn_dot4_f32_fp8_fp8(
                    static_cast<uint32_t>(e0[1]), a.z, p0);
                p1 = __builtin_amdgcn_dot4_f32_fp8_fp8(
                    static_cast<uint32_t>(e1[1]), a.w, p1);
                p0 = __builtin_amdgcn_dot4_f32_fp8_fp8(
                    static_cast<uint32_t>(e2[1]), b.z, p0);
                p1 = __builtin_amdgcn_dot4_f32_fp8_fp8(
                    static_cast<uint32_t>(e3[1]), b.w, p1);
                if constexpr (kFold)
                    acc[t] += p0 + p1;
                else
                    acc[t] = __builtin_fmaf(p0 + p1, ws, acc[t]);
            }
        }
    }

    __shared__ float red[kGemvWarps][kRows][32];
    #pragma unroll
    for (uint32_t t = 0u; t < kRows; ++t)
        red[warp][t][lane] = acc[t];
    detail::lds_barrier();

    if (warp == 0u) {
        #pragma unroll
        for (uint32_t t = 0u; t < kRows; ++t) {
            float s = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < kGemvWarps; ++w)
                s += red[w][t][lane];
            if ((kExact || t < rows) && o_raw < out_features) {
                float v = s;
                if constexpr (kFold)
                    v *= epi;
                v *= activation_scales[static_cast<size_t>(t) * as_row_floats];
                const size_t out_idx = static_cast<size_t>(t) * output_row_stride + o;
                if (output_dtype == static_cast<uint32_t>(Mxfp4GemmOutputDType::BF16)) {
                    static_cast<shelf::bf16_t*>(output)[out_idx] =
                        shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
                } else {
                    static_cast<float*>(output)[out_idx] = v;
                }
            }
        }
    }
}

constexpr uint32_t k2dThreads = 256u;
constexpr uint32_t k2dRowsPerBlock = kMxfp4GemmPrefill2dRowsPerBlock;
constexpr uint32_t k2dKChunk = kMxfp4GemmPrefill2dKChunk;
constexpr uint32_t k2dOutBlockFixed = kMxfp4GemmPrefill2dOutBlock;

// Prefill: one block evaluates 256 activation rows x kBn outputs with 8 waves.
// Each wave expands its share of the 16-output x 32-K weight blocks into LDS
// once per 128-K chunk and reuses them across 4 activation row tiles, so the
// E2M1 -> E4M3 expansion (the dominant ALU cost of this format) is paid once
// per weight fragment instead of once per row tile. E8M0 scales are staged as
// bytes and applied per 32-K block, exactly like the row-block kernels, so the
// accumulation order and the result are unchanged.
// The activation plane is the row-reference folded form (see the row-block kernels):
// the K loop carries no activation scale and the epilogue applies the row reference
// once. With kFold the WMMA fragments chain straight through K; without it each
// 32 K block keeps its own weight E8M0 rescale.
// The prefill 2D variant requires full 64-output blocks: shapes with a partial
// output block stay on the row-block family, whose per-output guard is already
// part of that kernel. Keeping the guard out of this kernel is also what keeps
// the non-folded variant inside the register contract.
template <uint32_t kBn, bool kFold>
__global__ void __launch_bounds__(k2dThreads) gemm_mxfp4_w4a8_prefill_2d_kernel(
    const uint8_t* __restrict__ weight_codes,
    const uint8_t* __restrict__ weight_scales,
    const uint8_t* __restrict__ weight_ref,
    const uint8_t* __restrict__ activation_codes,
    const float* __restrict__ activation_scales,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t rows,
    const uint32_t out_features,
    const uint32_t k_padded,
    const uint32_t weight_scale_stride,
    const uint32_t activation_code_stride,
    const uint32_t activation_scale_stride,
    const uint32_t output_row_stride) {
    constexpr uint32_t kNtTotal = kBn / kTileOut;
    constexpr uint32_t kKb = k2dKChunk / kGroupElements;
    constexpr uint32_t kNtPerWave = kNtTotal / 2u;
    constexpr uint32_t kSlotsPerWave = (kNtTotal * kKb) / 8u;
    static_assert(kBn == 64u || kBn == 128u, "prefill 2D output block");

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m_lane = lane & 15u;
    const uint32_t k_group = lane >> 4u;
    const uint32_t wave_m = wave & 3u;
    const uint32_t wave_n = wave >> 2u;

    const uint32_t out_block_start = blockIdx.x * kBn;
    const uint32_t row_start = blockIdx.y * k2dRowsPerBlock;
    if (out_block_start >= out_features || row_start >= rows)
        return;

    const uint32_t nb = k_padded >> 5;
    const uint32_t as_row_floats = activation_scale_stride >> 2u;
    const uint32_t row_base = row_start + wave_m * 4u * kTileRow;

    // The activation fragment block is addressed by lane slot, exactly as in the
    // row-block kernels: lane L carries the L&15 output row of the tile and the
    // L>>4 half of each 16-K fragment.
    const uint8_t* arow[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        arow[t] = activation_codes +
            (static_cast<size_t>(row_base >> 4) + static_cast<size_t>(t)) *
                (static_cast<size_t>(activation_code_stride) * 16u) +
            static_cast<size_t>(lane) * kFragLaneBytes;
    }

    __shared__ int32x2_t w0f_lds[kNtTotal][kKb][32];
    __shared__ int32x2_t w1f_lds[kNtTotal][kKb][32];
    __shared__ uint8_t ws_lds[kNtTotal][kKb][16];
    __shared__ uint2 mag_lds[16];
    __shared__ float smem_as[k2dRowsPerBlock];
    for (uint32_t r = tid; r < k2dRowsPerBlock; r += k2dThreads) {
            const uint32_t rr = row_start + r;
        smem_as[r] = rr < rows
            ? activation_scales[static_cast<size_t>(rr) * as_row_floats]
            : 0.0f;
    }
    uint8_t ref_lds[kNtTotal];
    if constexpr (kFold) {
        if (wave == 0u)
            mxfp4_mag_lds(mag_lds, lane);
        #pragma unroll
        for (uint32_t nt = 0; nt < kNtTotal; ++nt) {
            const uint32_t o_ref = out_block_start + nt * kTileOut + m_lane;
            ref_lds[nt] = weight_ref[o_ref];
        }
        detail::lds_barrier();
    }

    float8_t acc[4][kNtPerWave];
    #pragma unroll
    for (int t = 0; t < 4; ++t)
        #pragma unroll
        for (uint32_t nt = 0; nt < kNtPerWave; ++nt)
            acc[t][nt] = float8_t MXFP4_ZERO8;

    for (uint32_t cb = 0; cb < k_padded / k2dKChunk; ++cb) {
        #pragma unroll
        for (uint32_t s = 0; s < kSlotsPerWave; ++s) {
            const uint32_t slot = wave + s * 8u;
            const uint32_t nt = slot % kNtTotal;
            const uint32_t kb = slot / kNtTotal;
            const uint32_t o_stage = out_block_start + nt * kTileOut + m_lane;
            const uint32_t ib = cb * kKb + kb;
            const uint8_t* wrow = weight_codes +
                static_cast<size_t>(o_stage >> 4) * (static_cast<size_t>(nb) * kWeightBlockBytes) +
                static_cast<size_t>(o_stage & 15u) * 16u + k_group * 8u;
            int32x2_t w0 = {};
            int32x2_t w1 = {};
            if constexpr (kFold) {
                const uint32_t d = mxfp4_fold_d(
                    ref_lds[nt], weight_scales[static_cast<size_t>(o_stage) *
                                               weight_scale_stride + ib]);
                const uint2 mg = mag_lds[d];
                mxfp4_weight_pair(wrow + static_cast<size_t>(ib) * kWeightBlockBytes,
                                  mg.x, mg.y, w0, w1);
            } else {
                mxfp4_weight_pair(wrow + static_cast<size_t>(ib) * kWeightBlockBytes,
                                  kFoldMag[0][0], kFoldMag[0][1], w0, w1);
                if (k_group == 0u) {
                    ws_lds[nt][kb][m_lane] = weight_scales[
                        static_cast<size_t>(o_stage) * weight_scale_stride + ib];
                }
            }
            w0f_lds[nt][kb][lane] = w0;
            w1f_lds[nt][kb][lane] = w1;
        }
        detail::lds_barrier();


        auto compute_kb = [&](uint32_t kb) {
            int32x2_t wf0[kNtPerWave];
            int32x2_t wf1[kNtPerWave];
            float wsv[kNtPerWave];
            #pragma unroll
            for (uint32_t nt = 0; nt < kNtPerWave; ++nt) {
                const uint32_t nt_glob = wave_n * kNtPerWave + nt;
                wf0[nt] = w0f_lds[nt_glob][kb][lane];
                wf1[nt] = w1f_lds[nt_glob][kb][lane];
                wsv[nt] = mxfp4_e8m0_f32(ws_lds[nt_glob][kb][m_lane]);
            }
            const uint32_t ib = cb * kKb + kb;
            const uint32_t aoff = (ib >> 1) * kFragBlockBytes + (ib & 1u) * 16u;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int32x2_t a0 = {};
                int32x2_t a1 = {};
                if ((row_base + static_cast<uint32_t>(t) * kTileRow + m_lane) < rows) {
                    const uint8_t* ap = arow[t] + aoff;
                    a0 = *reinterpret_cast<const int32x2_t*>(ap);
                    a1 = *reinterpret_cast<const int32x2_t*>(ap + 8u);
                }
                #pragma unroll
                for (uint32_t nt = 0; nt < kNtPerWave; ++nt) {
                    if constexpr (kFold) {
                        float8_t c = acc[t][nt];
                        c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, wf0[nt], c);
                        acc[t][nt] =
                            __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, wf1[nt], c);
                        continue;
                    }
                    float8_t c = float8_t MXFP4_ZERO8;
                    c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, wf0[nt], c);
                    c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, wf1[nt], c);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[t][nt][j] = __builtin_fmaf(c[j], wsv[nt], acc[t][nt][j]);
                }
            }
        };
        // The folded variant chains one WMMA accumulator through the four 32-K
        // blocks of a 128-K group and schedules well fully unrolled. The unfolded
        // variant keeps a separate product per block and then rescales it, which
        // makes the fully unrolled body exceed the register budget, so it walks
        // the blocks one at a time.
        if constexpr (kFold) {
            #pragma unroll
            for (uint32_t kb = 0; kb < kKb; ++kb) compute_kb(kb);
        } else {
            #pragma unroll 1
            for (uint32_t kb = 0; kb < kKb; ++kb) compute_kb(kb);
        }
        detail::lds_barrier();
    }

    #pragma unroll
    for (uint32_t nt = 0; nt < kNtPerWave; ++nt) {
        const uint32_t o_self = out_block_start + (wave_n * kNtPerWave + nt) * kTileOut + m_lane;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t r_base = row_base + static_cast<uint32_t>(t) * kTileRow + 8u * k_group;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t r = r_base + static_cast<uint32_t>(j);
                if (r >= rows)
                    continue;
                float v = acc[t][nt][j];
                v *= smem_as[r - row_start];
                if constexpr (kFold)
                    v *= mxfp4_e8m0_f32(ref_lds[wave_n * kNtPerWave + nt]);
                const size_t out_idx = static_cast<size_t>(r) * output_row_stride + o_self;
                if (output_dtype == static_cast<uint32_t>(Mxfp4GemmOutputDType::BF16)) {
                    static_cast<shelf::bf16_t*>(output)[out_idx] =
                        shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
                } else {
                    static_cast<float*>(output)[out_idx] = v;
                }
            }
        }
    }
}

// MoE grouped W4A8 linear: one workgroup per (16-output tile, group). A group is up to
// kMxfp4GemmRowTile activation rows that all belong to one expert, named by the group
// table the routing plan writes (kernels/optimized/moe/router.h), so the expert index,
// the activation row tile and the output row tile are all decided by the group index g:
// group g owns plane rows [g * kTileRow, g * kTileRow + kTileRow) and the same rows of
// the output. The weight planes are rank-3: expert e starts at weight_codes +
// e * codes_batch_stride, weight_scales + e * scales_batch_stride and weight_ref +
// e * weight_rows, while rows / cols / k_padded still describe one expert.
// out_features is a multiple of kTileOut for MoE geometries, so there is no column guard.
// Rows past group_rows[g] are computed but not stored.
template <bool kFold>
__global__ void __launch_bounds__(kThreadsPerBlock) gemm_mxfp4_w4a8_grouped_kernel(
    const uint8_t* __restrict__ weight_codes,
    const uint8_t* __restrict__ weight_scales,
    const uint8_t* __restrict__ weight_ref,
    const uint8_t* __restrict__ activation_codes,
    const float* __restrict__ activation_scales,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t out_features,
    const uint32_t k_padded,
    const uint64_t codes_batch_stride,
    const uint64_t scales_batch_stride,
    const uint32_t weight_rows,
    const uint32_t weight_scale_stride,
    const uint32_t activation_code_stride,
    const uint32_t activation_scale_stride,
    const uint32_t output_row_stride,
    const uint32_t* __restrict__ group_expert,
    const uint32_t* __restrict__ group_rows,
    const uint32_t* __restrict__ group_row_base,
    const uint32_t* __restrict__ group_count) {
    const uint32_t g = blockIdx.y;
    if (g >= group_count[0])
        return;
    const uint32_t base = group_row_base != nullptr ? group_row_base[g] : g;
    (void)out_features;
    const uint32_t tid = threadIdx.x;
    const uint32_t m_lane = tid & 15u;
    const uint32_t k_group = tid >> 4u;
    const uint32_t rows_here = group_rows[g];
    const uint32_t expert = group_expert[g];

    const uint32_t nb = k_padded >> 5;
    const uint32_t ng = k_padded >> 7;
    const uint32_t as_row_floats = activation_scale_stride >> 2u;

    const uint32_t out_start = blockIdx.x * kTileOut;
    const uint32_t o_self = out_start + m_lane;

    const uint8_t* wrow = weight_codes +
        static_cast<size_t>(expert) * static_cast<size_t>(codes_batch_stride) +
        static_cast<size_t>(o_self >> 4) * (static_cast<size_t>(nb) * kWeightBlockBytes) +
        static_cast<size_t>(o_self & 15u) * 16u + k_group * 8u;
    const uint8_t* wsrow = weight_scales +
        static_cast<size_t>(expert) * static_cast<size_t>(scales_batch_stride) +
        static_cast<size_t>(o_self) * weight_scale_stride;
    const uint8_t* arow = activation_codes +
        static_cast<size_t>(base) * (static_cast<size_t>(activation_code_stride) * 16u) +
        static_cast<size_t>(tid) * kFragLaneBytes;

    __shared__ uint2 mag_lds[16];
    int ref = 0;
    float epi = 1.0f;
    if constexpr (kFold) {
        mxfp4_mag_lds(mag_lds, tid);
        ref = static_cast<int>(
            weight_ref[static_cast<size_t>(expert) * weight_rows + o_self]);
        epi = mxfp4_e8m0_f32(static_cast<uint8_t>(ref));
        detail::lds_barrier();
    }

    float8_t acc = float8_t MXFP4_ZERO8;
    #pragma unroll 4
    for (uint32_t ag = 0; ag < ng; ++ag) {
        #pragma unroll
        for (uint32_t u = 0; u < 4u; ++u) {
            const uint32_t ib = ag * 4u + u;
            uint32_t t0 = kFoldMag[0][0];
            uint32_t t1 = kFoldMag[0][1];
            float ws = 0.0f;
            if constexpr (kFold) {
                const uint2 mg = mag_lds[mxfp4_fold_d(ref, wsrow[ib])];
                t0 = mg.x;
                t1 = mg.y;
            } else {
                ws = mxfp4_e8m0_f32(wsrow[ib]);
            }
            int32x2_t w0 = {};
            int32x2_t w1 = {};
            mxfp4_weight_pair(wrow + static_cast<size_t>(ib) * kWeightBlockBytes, t0, t1, w0, w1);
            const uint32_t aoff = (ib >> 1) * kFragBlockBytes + (ib & 1u) * 16u;
            const uint8_t* ap = arow + aoff;
            const int32x2_t a0 = *reinterpret_cast<const int32x2_t*>(ap);
            const int32x2_t a1 = *reinterpret_cast<const int32x2_t*>(ap + 8u);
            if constexpr (kFold) {
                acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, w0, acc);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, w1, acc);
            } else {
                float8_t c = float8_t MXFP4_ZERO8;
                c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, w0, c);
                c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, w1, c);
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[j] = __builtin_fmaf(c[j], ws, acc[j]);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t inside = 8u * k_group + static_cast<uint32_t>(j);
        if (inside >= rows_here)
            continue;
        const uint32_t r = base * kTileRow + inside;
        float v = acc[j];
        if constexpr (kFold)
            v *= epi;
        v *= activation_scales[static_cast<size_t>(r) * as_row_floats];
        const size_t out_idx = static_cast<size_t>(r) * output_row_stride + o_self;
        if (output_dtype == static_cast<uint32_t>(Mxfp4GemmOutputDType::BF16)) {
            static_cast<shelf::bf16_t*>(output)[out_idx] =
                shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
        } else {
            static_cast<float*>(output)[out_idx] = v;
        }
    }
}

// Launch parameters shared by the three kernel families.
struct LaunchArgs {
    const uint8_t* weight_codes;
    const uint8_t* weight_scales;
    const uint8_t* weight_ref;
    const uint8_t* activation_codes;
    const float* activation_scales;
    void* output;
    uint32_t output_dtype;
    uint32_t rows;
    uint32_t out_features;
    uint32_t k_padded;
    uint32_t weight_scale_stride;
    uint32_t activation_code_stride;
    uint32_t activation_scale_stride;
    uint32_t output_row_stride;
};

#define MXFP4_ARGS(a)                                                             \
    a.weight_codes, a.weight_scales, a.weight_ref, a.activation_codes,             \
        a.activation_scales, a.output, a.output_dtype, a.rows, a.out_features,      \
        a.k_padded, a.weight_scale_stride, a.activation_code_stride,                \
        a.activation_scale_stride, a.output_row_stride

// Two shapes per geometry: the weight E8M0 folded into the E4M3 operand (then the
// WMMA fragments chain through K) or applied per 32 K block.
template <int MB>
hipError_t launch_rowblock(const LaunchArgs& a, hipStream_t stream) {
    const dim3 grid((a.out_features + kTileOut - 1u) / kTileOut,
                    (a.rows + MB * kTileRow - 1u) / (MB * kTileRow), 1);
    if (a.weight_ref != nullptr)
        gemm_mxfp4_w4a8_wmma_kernel<MB, true><<<grid, kThreadsPerBlock, 0, stream>>>(
            MXFP4_ARGS(a));
    else
        gemm_mxfp4_w4a8_wmma_kernel<MB, false><<<grid, kThreadsPerBlock, 0, stream>>>(
            MXFP4_ARGS(a));
    return hipGetLastError();
}

template <uint32_t kRows, bool kExact>
hipError_t launch_gemv(const LaunchArgs& a, hipStream_t stream) {
    const dim3 grid((a.out_features + kGemvOutPerWarp - 1u) / kGemvOutPerWarp, 1, 1);
    if (a.weight_ref != nullptr)
        gemv_mxfp4_w4a8_kernel<kRows, kExact, true>
            <<<grid, kGemvThreads, 0, stream>>>(MXFP4_ARGS(a));
    else
        gemv_mxfp4_w4a8_kernel<kRows, kExact, false>
            <<<grid, kGemvThreads, 0, stream>>>(MXFP4_ARGS(a));
    return hipGetLastError();
}

template <int MB, int SPLIT>
hipError_t launch_splitk(const LaunchArgs& a, hipStream_t stream) {
    const dim3 grid((a.out_features + kTileOut - 1u) / kTileOut,
                    (a.rows + MB * kTileRow - 1u) / (MB * kTileRow), 1);
    if (a.weight_ref != nullptr)
        gemm_mxfp4_w4a8_splitk_kernel<MB, SPLIT, true>
            <<<grid, kThreadsPerBlock * SPLIT, 0, stream>>>(MXFP4_ARGS(a));
    else
        gemm_mxfp4_w4a8_splitk_kernel<MB, SPLIT, false>
            <<<grid, kThreadsPerBlock * SPLIT, 0, stream>>>(MXFP4_ARGS(a));
    return hipGetLastError();
}

template <bool kFold>
hipError_t launch_prefill_2d(const LaunchArgs& a, hipStream_t stream) {
    const dim3 grid2d((a.out_features + k2dOutBlockFixed - 1u) / k2dOutBlockFixed,
                      a.rows / k2dRowsPerBlock, 1);
    gemm_mxfp4_w4a8_prefill_2d_kernel<k2dOutBlockFixed, kFold>
        <<<grid2d, k2dThreads, 0, stream>>>(MXFP4_ARGS(a));
    return hipGetLastError();
}

#if !defined(SHELF_GPU_MCU_HSACO)
}
#endif

bool mxfp4_splitk_supported(uint32_t rows, uint32_t out_features, uint32_t k_padded) {
    return rows >= 1u && rows <= kMxfp4GemmSplitKMaxRows && out_features != 0u &&
           (out_features & 15u) == 0u && (k_padded & 127u) == 0u;
}

hipError_t launch_gemm_mxfp4_w4a8_wmma(
    const Mxfp4GemmConfig& config,
    const uint8_t* weight_codes,
    const uint8_t* weight_scales,
    const uint8_t* weight_ref,
    const int8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Mxfp4GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream) {
    if (rows == 0u || out_features == 0u || k_padded == 0u)
        return hipSuccess;
    if ((k_padded & 127u) != 0u)
        return hipErrorNotSupported;
    const LaunchArgs a{weight_codes, weight_scales, weight_ref,
                       reinterpret_cast<const uint8_t*>(activation_codes), activation_scales,
                       output, static_cast<uint32_t>(output_dtype), rows, out_features, k_padded,
                       weight_scale_stride_bytes, activation_code_stride_bytes,
                       activation_scale_stride_bytes, output_row_stride};
    if (config.id == Mxfp4GemmConfigId::Prefill2D) {
        // BN 128 was measured and rejected: the non-folded per-K32 rescale needs
        // 16 float8 accumulators per wave and the kernel loses 1.8x to BN 64.
        if ((k_padded % k2dKChunk) != 0u || (rows % k2dRowsPerBlock) != 0u ||
            out_features < k2dOutBlockFixed ||
            (out_features % k2dOutBlockFixed) != 0u)
            return hipErrorNotSupported;
        return weight_ref != nullptr ? launch_prefill_2d<true>(a, stream)
                                     : launch_prefill_2d<false>(a, stream);
    }
    if (config.id == Mxfp4GemmConfigId::Gemv) {
        if (rows > kMxfp4GemmGemvMaxRows)
            return hipErrorNotSupported;
        switch (rows) {
            case 1u: return launch_gemv<1u, true>(a, stream);
            case 2u: return launch_gemv<2u, true>(a, stream);
            case 3u: return launch_gemv<4u, false>(a, stream);
            case 4u: return launch_gemv<4u, true>(a, stream);
            case 5u:
            case 6u:
            case 7u: return launch_gemv<8u, false>(a, stream);
            default: return launch_gemv<8u, true>(a, stream);
        }
    }
    switch (config.id) {
    case Mxfp4GemmConfigId::RowBlock4:
        return launch_rowblock<4>(a, stream);
    case Mxfp4GemmConfigId::RowBlock2:
        return launch_rowblock<2>(a, stream);
    case Mxfp4GemmConfigId::RowBlock1:
    default:
        return launch_rowblock<1>(a, stream);
    }
}

hipError_t launch_gemm_mxfp4_w4a8_splitk(
    uint32_t split_k,
    const uint8_t* weight_codes,
    const uint8_t* weight_scales,
    const uint8_t* weight_ref,
    const int8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Mxfp4GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream,
    uint32_t split_mb) {
    if (rows == 0u || out_features == 0u || k_padded == 0u)
        return hipSuccess;
    if ((k_padded & 127u) != 0u || (out_features & 15u) != 0u)
        return hipErrorNotSupported;
    const LaunchArgs a{weight_codes, weight_scales, weight_ref,
                       reinterpret_cast<const uint8_t*>(activation_codes), activation_scales,
                       output, static_cast<uint32_t>(output_dtype), rows, out_features, k_padded,
                       weight_scale_stride_bytes, activation_code_stride_bytes,
                       activation_scale_stride_bytes, output_row_stride};
    const uint32_t mb = (split_mb == 1u || split_mb == 2u)
        ? split_mb
        : ((rows > 32u && out_features >= 1024u) ? 2u : 1u);
    if (mb == 1u) {
        if (split_k == 2u)
            return launch_splitk<1, 2>(a, stream);
        if (split_k == 8u)
            return launch_splitk<1, 8>(a, stream);
        return launch_splitk<1, 4>(a, stream);
    }
    if (split_k == 2u)
        return launch_splitk<2, 2>(a, stream);
    if (split_k == 4u)
        return launch_splitk<2, 4>(a, stream);
    return launch_splitk<2, 8>(a, stream);
}

#if !defined(SHELF_GPU_MCU_HSACO)
hipError_t launch_gemm_mxfp4_w4a8_auto(
    const Mxfp4GemmConfig& config,
    const uint8_t* weight_codes,
    const uint8_t* weight_scales,
    const uint8_t* weight_ref,
    const int8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Mxfp4GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream) {
    if (config.id == Mxfp4GemmConfigId::SplitK) {
        return launch_gemm_mxfp4_w4a8_splitk(
            config.split_k, weight_codes, weight_scales, weight_ref, activation_codes,
            activation_scales, output, output_dtype, rows, out_features,
            k_padded, weight_scale_stride_bytes, activation_code_stride_bytes,
            activation_scale_stride_bytes, output_row_stride, stream, config.split_mb);
    }
    return launch_gemm_mxfp4_w4a8_wmma(
        config, weight_codes, weight_scales, weight_ref, activation_codes, activation_scales,
        output, output_dtype, rows, out_features, k_padded,
        weight_scale_stride_bytes, activation_code_stride_bytes, activation_scale_stride_bytes,
        output_row_stride, stream);
}
#endif

hipError_t launch_gemm_mxfp4_w4a8_grouped_split(
    const uint8_t* weight_codes,
    const uint8_t* weight_scales,
    const uint8_t* weight_ref,
    const int8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Mxfp4GemmOutputDType output_dtype,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_rows,
    uint64_t weight_codes_batch_stride_bytes,
    uint64_t weight_scales_batch_stride_bytes,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    const uint32_t* group_expert,
    const uint32_t* group_rows,
    const uint32_t* group_row_base,
    const uint32_t* group_count,
    uint32_t group_capacity,
    hipStream_t stream) {
    if (weight_codes == nullptr || weight_scales == nullptr || activation_codes == nullptr ||
        activation_scales == nullptr || output == nullptr || group_expert == nullptr ||
        group_rows == nullptr || group_count == nullptr)
        return hipErrorInvalidValue;
    if (out_features == 0u || (out_features & 15u) != 0u)
        return hipErrorInvalidValue;
    if ((k_padded & 127u) != 0u || weight_rows == 0u || (weight_rows & 15u) != 0u)
        return hipErrorInvalidValue;
    const uint32_t nb = k_padded >> 5;
    if (weight_scale_stride_bytes != nb)
        return hipErrorInvalidValue;
    if (weight_codes_batch_stride_bytes !=
        ::shelf::quantization::mxfp4::mxfp4_native_codes_batch_stride_bytes(weight_rows, k_padded))
        return hipErrorInvalidValue;
    if (weight_scales_batch_stride_bytes !=
        ::shelf::quantization::mxfp4::mxfp4_native_scale_batch_stride_bytes(weight_rows, k_padded))
        return hipErrorInvalidValue;
    if (activation_code_stride_bytes < k_padded || (activation_code_stride_bytes & 15u) != 0u)
        return hipErrorInvalidValue;
    if (activation_scale_stride_bytes < 4u || (activation_scale_stride_bytes & 15u) != 0u)
        return hipErrorInvalidValue;
    if (output_row_stride < out_features)
        return hipErrorInvalidValue;
    if (group_capacity == 0u || group_capacity > 65535u)
        return hipErrorInvalidValue;
    const dim3 grid(out_features / kTileOut, group_capacity, 1);
    #define MXFP4_GROUPED_ARGS                                                        \
        weight_codes, weight_scales, weight_ref,                                       \
            reinterpret_cast<const uint8_t*>(activation_codes), activation_scales,      \
            output, static_cast<uint32_t>(output_dtype), out_features, k_padded,        \
            weight_codes_batch_stride_bytes, weight_scales_batch_stride_bytes,          \
            weight_rows, weight_scale_stride_bytes, activation_code_stride_bytes,       \
            activation_scale_stride_bytes, output_row_stride, group_expert, group_rows, \
            group_row_base, group_count
    if (weight_ref != nullptr)
        SHELF_M5_TRIPLE_LAUNCH((gemm_mxfp4_w4a8_grouped_kernel<true>), grid, kThreadsPerBlock, 0, stream, MXFP4_GROUPED_ARGS);
    else
        SHELF_M5_TRIPLE_LAUNCH((gemm_mxfp4_w4a8_grouped_kernel<false>), grid, kThreadsPerBlock, 0, stream, MXFP4_GROUPED_ARGS);
    #undef MXFP4_GROUPED_ARGS
    return hipGetLastError();
}

#if !defined(SHELF_GPU_MCU_HSACO)
hipError_t launch_gemm_mxfp4_w4a8_grouped(
    const uint8_t* weight_codes,
    const uint8_t* weight_scales,
    const uint8_t* weight_ref,
    const int8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Mxfp4GemmOutputDType output_dtype,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_rows,
    uint64_t weight_codes_batch_stride_bytes,
    uint64_t weight_scales_batch_stride_bytes,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    const uint32_t* group_expert,
    const uint32_t* group_rows,
    const uint32_t* group_count,
    uint32_t group_capacity,
    hipStream_t stream) {
    return launch_gemm_mxfp4_w4a8_grouped_split(
        weight_codes, weight_scales, weight_ref, activation_codes, activation_scales, output,
        output_dtype, out_features, k_padded, weight_rows, weight_codes_batch_stride_bytes,
        weight_scales_batch_stride_bytes, weight_scale_stride_bytes,
        activation_code_stride_bytes, activation_scale_stride_bytes, output_row_stride,
        group_expert, group_rows, nullptr, group_count, group_capacity, stream);
}
#endif

#undef MXFP4_ARGS
#undef MXFP4_ZERO8

#if defined(SHELF_GPU_MCU_HSACO)
}
#endif
}  // namespace shelf::kernel
