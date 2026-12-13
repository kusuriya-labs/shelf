#include <shelf/kernels/optimized/linear/fp8.h>
#include <shelf/core/memory/types.h>
#include <shelf/quantization/fp8/fp8_frag.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstddef>
#include <cstdlib>

namespace shelf::kernel {

namespace {

using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using int32x4_t = int32_t __attribute__((ext_vector_type(4)));
using float8_t = float __attribute__((ext_vector_type(8)));

using namespace shelf::quantization::fp8;

constexpr uint32_t kTileOut = 16u;
constexpr uint32_t kTileRow = kFp8FinegrainedGemmRowTile;
constexpr uint32_t kThreadsPerBlock = 32u;

#define FP8_ZERO8 {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}

#define FP8_LOAD4(p, lo, hi)                                                   \
    do {                                                                        \
        lo = *reinterpret_cast<const int32x4_t*>(p);                            \
        hi = *reinterpret_cast<const int32x4_t*>((p) + 16u);                    \
    } while (0)

#define FP8_WMM4(c, al, ah, wl, wh)                                            \
    do {                                                                        \
        c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(               \
            int32x2_t{(al)[0], (al)[1]}, int32x2_t{(wl)[0], (wl)[1]}, c);       \
        c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(               \
            int32x2_t{(al)[2], (al)[3]}, int32x2_t{(wl)[2], (wl)[3]}, c);       \
        c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(               \
            int32x2_t{(ah)[0], (ah)[1]}, int32x2_t{(wh)[0], (wh)[1]}, c);       \
        c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(               \
            int32x2_t{(ah)[2], (ah)[3]}, int32x2_t{(wh)[2], (wh)[3]}, c);       \
    } while (0)

template <int MB>
__global__ void __launch_bounds__(kThreadsPerBlock) gemm_fp8_finegrained_w8a8_wmma_kernel(
    const uint8_t* __restrict__ weight_codes,
    const float* __restrict__ weight_scales,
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
    const uint32_t output_row_stride,
    const uint32_t w_scale_shift) {
    const uint32_t tid = threadIdx.x;

    const uint32_t m_lane = tid & 15u;
    const uint32_t k_group = tid >> 4;

    const uint32_t out_start = blockIdx.x * kTileOut;
    const uint32_t row_start = blockIdx.y * (MB * kTileRow);

    extern __shared__ float smem[];

    if (out_start >= out_features || row_start >= rows)
        return;

    const bool out_valid = out_start + m_lane < out_features;
    const uint32_t o_self = out_start + m_lane;

    const uint8_t* wrow = weight_codes +
        static_cast<size_t>(out_start >> 4) * (static_cast<size_t>(k_padded) * 16u) +
        tid * kFragLaneBytes;
    const float* wsrow = weight_scales +
        static_cast<size_t>(o_self >> 7) * (weight_scale_stride / 4u);

    const uint8_t* arow[MB];
    #pragma unroll
    for (int t = 0; t < MB; ++t) {
        arow[t] = activation_codes +
            (static_cast<size_t>(row_start >> 4) + static_cast<size_t>(t)) *
                (static_cast<size_t>(activation_code_stride) * 16u) +
            tid * kFragLaneBytes;
    }

    float8_t acc[MB];
    #pragma unroll
    for (int t = 0; t < MB; ++t)
        acc[t] = float8_t FP8_ZERO8;

    const bool full_tile = (out_start + kTileOut <= out_features);

    auto run_k_loop = [&]<bool kGuarded>() {
        const uint32_t groups = k_padded >> 7;
        const uint32_t as_row_floats = activation_scale_stride >> 2u;
        const uint32_t scale_col_shift = w_scale_shift - 1u;
        for (uint32_t ag = 0; ag < groups; ++ag) {
            for (uint32_t s = tid; s < 2u * MB * 8u; s += kThreadsPerBlock) {
                const uint32_t kg = s / (MB * 8u);
                const uint32_t t = (s >> 3u) % MB;
                const uint32_t j = s & 7u;
                const uint32_t rr = row_start + t * kTileRow + 8u * kg + j;
                smem[s] = (rr < rows)
                              ? activation_scales[static_cast<size_t>(rr) * as_row_floats + ag]
                              : 0.0f;
            }
            detail::lds_barrier();
            const uint32_t blk0 = ag * 2u;
            #pragma unroll
            for (uint32_t bj = 0; bj < 2u; ++bj) {
                const uint32_t blk = blk0 + bj;
                const uint8_t* wp = wrow + static_cast<size_t>(blk) * kFragBlockBytes;
                int32x4_t wl = {0, 0, 0, 0};
                int32x4_t wh = {0, 0, 0, 0};
                float ws = 0.0f;
                if constexpr (!kGuarded) {
                    FP8_LOAD4(wp, wl, wh);
                    ws = wsrow[(blk >> scale_col_shift)];
                } else if (out_valid) {
                    FP8_LOAD4(wp, wl, wh);
                    ws = wsrow[(blk >> scale_col_shift)];
                }
                #pragma unroll
                for (int t = 0; t < MB; ++t) {
                    int32x4_t al = {0, 0, 0, 0};
                    int32x4_t ah = {0, 0, 0, 0};
                    const uint8_t* ap = arow[t] + static_cast<size_t>(blk) * kFragBlockBytes;
                    if constexpr (!kGuarded) {
                        FP8_LOAD4(ap, al, ah);
                    } else if ((row_start + static_cast<uint32_t>(t) * kTileRow + m_lane) < rows) {
                        FP8_LOAD4(ap, al, ah);
                    }
                    float8_t c = float8_t FP8_ZERO8;
                    FP8_WMM4(c, al, ah, wl, wh);
                    const uint32_t as_slot = (k_group * MB + static_cast<uint32_t>(t)) * 8u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[t][j] = __builtin_fmaf(
                            c[j], ws * smem[as_slot + static_cast<uint32_t>(j)], acc[t][j]);
                }
            }
            detail::lds_barrier();
        }
    };
    if (full_tile)
        run_k_loop.template operator()<false>();
    else
        run_k_loop.template operator()<true>();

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
            const float v = acc[t][j];
            const size_t out_idx = static_cast<size_t>(r) * output_row_stride + o_self;
            if (output_dtype == static_cast<uint32_t>(Fp8FinegrainedGemmOutputDType::BF16)) {
                static_cast<::shelf::bf16_t*>(output)[out_idx] =
                    ::shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
            } else {
                static_cast<float*>(output)[out_idx] = v;
            }
        }
    }
}

// MoE grouped W8A8 linear over rank-3 expert planes. The layout follows the dense
// 16-row kernel: one warp owns a 16-output column tile and one 16-row group tile, and
// the group table names the expert, the row count and the output row base. The
// activation plane is the per-token per-128-K FP8 group form produced by
// ACTIVATION_QUANTIZE_FP8_FINEGRAINED. Weight scales are the checkpoint's 128x128
// block scales; the FP8 codes are preshuffled into the gfx1201 fragment order.
__global__ void __launch_bounds__(kThreadsPerBlock)
gemm_fp8_finegrained_w8a8_grouped_kernel(
    const uint8_t* __restrict__ weight_codes,
    const float* __restrict__ weight_scales,
    const uint8_t* __restrict__ activation_codes,
    const float* __restrict__ activation_scales,
    void* __restrict__ output,
    const uint32_t output_dtype,
    const uint32_t out_features,
    const uint32_t k_padded,
    const uint64_t codes_batch_stride,
    const uint64_t scales_batch_stride,
    const uint32_t weight_scale_stride,
    const uint32_t activation_code_stride,
    const uint32_t activation_scale_stride,
    const uint32_t output_row_stride,
    const uint32_t* __restrict__ group_expert,
    const uint32_t* __restrict__ group_rows,
    const uint32_t* __restrict__ group_row_base,
    const uint32_t* __restrict__ group_count) {
    const uint32_t g = blockIdx.y;
    if (g >= group_count[0]) return;
    const uint32_t base = group_row_base != nullptr ? group_row_base[g] : g;
    const uint32_t expert = group_expert[g];
    const uint32_t rows_here = group_rows[g];

    const uint32_t tid = threadIdx.x;
    const uint32_t m_lane = tid & 15u;
    const uint32_t k_group = tid >> 4u;
    const uint32_t out_start = blockIdx.x * kTileOut;
    if (out_start >= out_features) return;
    const bool out_valid = out_start + m_lane < out_features;
    const uint32_t o_self = out_start + m_lane;

    const uint8_t* wrow = weight_codes +
        static_cast<size_t>(expert) * static_cast<size_t>(codes_batch_stride) +
        static_cast<size_t>(out_start >> 4) * (static_cast<size_t>(k_padded) * 16u) +
        static_cast<size_t>(tid) * kFragLaneBytes;
    const float* wsrow = weight_scales +
        static_cast<size_t>(expert) * (static_cast<size_t>(scales_batch_stride) / sizeof(float)) +
        static_cast<size_t>(o_self >> 7) * (weight_scale_stride / 4u);
    const uint8_t* arow = activation_codes +
        static_cast<size_t>(base) * (static_cast<size_t>(activation_code_stride) * 16u) +
        static_cast<size_t>(tid) * kFragLaneBytes;

    __shared__ float smem[16];
    float8_t acc = float8_t FP8_ZERO8;
    const uint32_t groups = k_padded >> 7;
    const uint32_t as_row_floats = activation_scale_stride >> 2u;
    for (uint32_t ag = 0; ag < groups; ++ag) {
        for (uint32_t s = tid; s < 16u; s += kThreadsPerBlock) {
            const uint32_t inside = 8u * (s >> 3u) + (s & 7u);
            const uint32_t r = base * kTileRow + inside;
            smem[s] = inside < rows_here
                          ? activation_scales[static_cast<size_t>(r) * as_row_floats + ag]
                          : 0.0f;
        }
        detail::lds_barrier();
        const uint32_t blk0 = ag * 2u;
        #pragma unroll
        for (uint32_t bj = 0; bj < 2u; ++bj) {
            const uint32_t blk = blk0 + bj;
            const uint8_t* wp = wrow + static_cast<size_t>(blk) * kFragBlockBytes;
            int32x4_t wl = {0, 0, 0, 0};
            int32x4_t wh = {0, 0, 0, 0};
            float ws = 0.0f;
            if (out_valid) {
                FP8_LOAD4(wp, wl, wh);
                ws = wsrow[(blk >> 1u)];
            }
            int32x4_t al = {0, 0, 0, 0};
            int32x4_t ah = {0, 0, 0, 0};
            const uint8_t* ap = arow + static_cast<size_t>(blk) * kFragBlockBytes;
            FP8_LOAD4(ap, al, ah);
            float8_t c = float8_t FP8_ZERO8;
            FP8_WMM4(c, al, ah, wl, wh);
            const uint32_t as_slot = k_group * 8u;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[j] = __builtin_fmaf(c[j], ws * smem[as_slot + static_cast<uint32_t>(j)],
                                        acc[j]);
        }
        detail::lds_barrier();
    }

    if (!out_valid) return;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t inside = 8u * k_group + static_cast<uint32_t>(j);
        if (inside >= rows_here) continue;
        const uint32_t r = base * kTileRow + inside;
        const float v = acc[j];
        const size_t out_idx = static_cast<size_t>(r) * output_row_stride + o_self;
        if (output_dtype == static_cast<uint32_t>(Fp8FinegrainedGemmOutputDType::BF16)) {
            static_cast<::shelf::bf16_t*>(output)[out_idx] =
                ::shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
        } else {
            static_cast<float*>(output)[out_idx] = v;
        }
    }
}

constexpr uint32_t k2dThreads = 256u;
constexpr uint32_t k2dOutBlock = kFp8FinegrainedGemmPrefill2dOutBlock;

// Prefill path: one block computes a 256 (rows) x 64 (outputs) tile with 8
// waves. Each wave reads one 16-output x 64-K weight fragment block per step,
// so the weight request per wave is one contiguous 1 KiB block. The FP8
// 128x128 scale is uniform across a 16-output tile.
template <bool kGuarded>
__global__ void __launch_bounds__(k2dThreads) gemm_fp8_finegrained_w8a8_wmma_prefill_2d_kernel(
    const uint8_t* __restrict__ weight_codes,
    const float* __restrict__ weight_scales,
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
    const uint32_t output_row_stride,
    const uint32_t w_scale_shift) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wave_m = wave & 3u;
    const uint32_t wave_n = wave >> 2;
    const uint32_t m_lane = lane & 15u;
    const uint32_t k_group = lane >> 4;

    const uint32_t out_block_start = blockIdx.x * k2dOutBlock;
    const uint32_t row_start = blockIdx.y * 16u * kTileRow;

    extern __shared__ float smem[];

    if (out_block_start >= out_features || row_start >= rows)
        return;

    const uint32_t row_base = row_start + wave_m * 4u * kTileRow;
    const uint8_t* arow[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        arow[t] = activation_codes +
            (static_cast<size_t>(row_base >> 4) + static_cast<size_t>(t)) *
                (static_cast<size_t>(activation_code_stride) * 16u) +
            lane * kFragLaneBytes;
    }

    float8_t acc[4][2];
    #pragma unroll
    for (int t = 0; t < 4; ++t)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[t][nt] = float8_t FP8_ZERO8;

    const uint32_t as_row_floats = activation_scale_stride >> 2u;
    const uint32_t groups = k_padded >> 7;
    const uint32_t scale_col_shift = w_scale_shift - 1u;
    for (uint32_t ag = 0; ag < groups; ++ag) {
        {
            const uint32_t wm = tid >> 6u;
            const uint32_t rem = tid & 63u;
            const uint32_t kg = rem >> 5u;
            const uint32_t t = (rem >> 3u) & 3u;
            const uint32_t j = rem & 7u;
            const uint32_t rr =
                row_start + wm * 4u * kTileRow + t * kTileRow + 8u * kg + j;
            smem[(ag & 1u) * 256u + tid] = (rr < rows)
                            ? activation_scales[static_cast<size_t>(rr) * as_row_floats + ag]
                            : 0.0f;
        }
        detail::lds_barrier();
        const uint32_t blk0 = ag * 2u;
        #pragma unroll
        for (uint32_t bj = 0; bj < 2u; ++bj) {
            const uint32_t blk = blk0 + bj;
            const uint32_t o_nt0 = out_block_start + wave_n * 2u * kTileOut + m_lane;
            const uint32_t o_nt1 = o_nt0 + kTileOut;
            int32x4_t wl0 = {0, 0, 0, 0};
            int32x4_t wh0 = {0, 0, 0, 0};
            int32x4_t wl1 = {0, 0, 0, 0};
            int32x4_t wh1 = {0, 0, 0, 0};
            float ws0 = 0.0f;
            float ws1 = 0.0f;
            if (!kGuarded || o_nt0 < out_features) {
                const uint8_t* wb = weight_codes +
                    static_cast<size_t>(o_nt0 >> 4) * (static_cast<size_t>(k_padded) * 16u) +
                    lane * kFragLaneBytes + static_cast<size_t>(blk) * kFragBlockBytes;
                FP8_LOAD4(wb, wl0, wh0);
                ws0 = weight_scales[static_cast<size_t>(o_nt0 >> 7) *
                                        (weight_scale_stride / 4u) +
                                    (blk >> scale_col_shift)];
            }
            if (!kGuarded || o_nt1 < out_features) {
                const uint8_t* wb = weight_codes +
                    static_cast<size_t>(o_nt1 >> 4) * (static_cast<size_t>(k_padded) * 16u) +
                    lane * kFragLaneBytes + static_cast<size_t>(blk) * kFragBlockBytes;
                FP8_LOAD4(wb, wl1, wh1);
                ws1 = weight_scales[static_cast<size_t>(o_nt1 >> 7) *
                                        (weight_scale_stride / 4u) +
                                    (blk >> scale_col_shift)];
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int32x4_t al, ah;
                FP8_LOAD4(arow[t] + static_cast<size_t>(blk) * kFragBlockBytes, al, ah);
                const uint32_t as_slot = ((wave_m * 2u + k_group) * 4u + static_cast<uint32_t>(t)) * 8u;
                float8_t c0 = float8_t FP8_ZERO8;
                float8_t c1 = float8_t FP8_ZERO8;
                FP8_WMM4(c0, al, ah, wl0, wh0);
                FP8_WMM4(c1, al, ah, wl1, wh1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[t][0][j] = __builtin_fmaf(
                        c0[j], ws0 * smem[(ag & 1u) * 256u + as_slot + j], acc[t][0][j]);
                    acc[t][1][j] = __builtin_fmaf(
                        c1[j], ws1 * smem[(ag & 1u) * 256u + as_slot + j], acc[t][1][j]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t o_self = out_block_start + wave_n * 2u * kTileOut +
                                    static_cast<uint32_t>(nt) * kTileOut + m_lane;
            if (kGuarded && o_self >= out_features)
                continue;
            const uint32_t r_base = row_base + static_cast<uint32_t>(t) * kTileRow + 8u * k_group;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t r = r_base + static_cast<uint32_t>(j);
                if (r >= rows)
                    continue;
                const float v = acc[t][nt][j];
                const size_t out_idx = static_cast<size_t>(r) * output_row_stride + o_self;
                if (output_dtype == static_cast<uint32_t>(Fp8FinegrainedGemmOutputDType::BF16)) {
                    static_cast<::shelf::bf16_t*>(output)[out_idx] =
                        ::shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
                } else {
                    static_cast<float*>(output)[out_idx] = v;
                }
            }
        }
    }
}

constexpr uint32_t k2dOutBlockWide = 128u;

template <bool kDeferScale>
__global__ void __launch_bounds__(k2dThreads)
    gemm_fp8_finegrained_w8a8_wmma_prefill_2d_wide_kernel(
        const uint8_t* __restrict__ weight_codes,
        const float* __restrict__ weight_scales,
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
        const uint32_t output_row_stride,
        const uint32_t w_scale_shift,
    const uint32_t swizzle_g) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t ww = wave & 3u;
    const uint32_t wa = wave >> 2;
    const uint32_t m_lane = lane & 15u;
    const uint32_t k_group = lane >> 4;

    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    if (swizzle_g > 1u) {
        const uint32_t per = swizzle_g * gridDim.x;
        const uint32_t L = bx + gridDim.x * by;
        bx = (L % per) / swizzle_g;
        by = (L / per) * swizzle_g + (L % per) % swizzle_g;
    }
    const uint32_t out_block_start = bx * k2dOutBlockWide;
    const uint32_t row_start = by * 8u * kTileRow;

    __shared__ float s_as[2][128];

    if (out_block_start >= out_features || row_start >= rows)
        return;

    const uint32_t row_base = row_start + wa * 4u * kTileRow;

    float8_t acc[4][2];
    #pragma unroll
    for (int t = 0; t < 4; ++t)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[t][nt] = float8_t FP8_ZERO8;

    const uint32_t as_row_floats = activation_scale_stride >> 2u;
    const uint32_t groups = k_padded >> 7;
    const uint32_t scale_col_shift = w_scale_shift - 1u;

    const uint8_t* arow[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        arow[t] = activation_codes +
            (static_cast<size_t>(row_base >> 4) + static_cast<size_t>(t)) *
                (static_cast<size_t>(activation_code_stride) * 16u) +
            lane * kFragLaneBytes;
    }

    const uint32_t o_nt0 = out_block_start + ww * 2u * kTileOut + m_lane;
    const uint32_t o_nt1 = o_nt0 + kTileOut;
    const uint8_t* wb0 = weight_codes +
        static_cast<size_t>(o_nt0 >> 4u) * (static_cast<size_t>(k_padded) * 16u) +
        lane * kFragLaneBytes;
    const uint8_t* wb1 = weight_codes +
        static_cast<size_t>(o_nt1 >> 4u) * (static_cast<size_t>(k_padded) * 16u) +
        lane * kFragLaneBytes;
    const float* ws0row = weight_scales +
        static_cast<size_t>(o_nt0 >> 7u) * (weight_scale_stride / 4u);
    const float* ws1row = weight_scales +
        static_cast<size_t>(o_nt1 >> 7u) * (weight_scale_stride / 4u);

    for (uint32_t ag = 0; ag < groups; ++ag) {
        if (tid < 128u)
            s_as[ag & 1u][tid] = activation_scales[static_cast<size_t>(row_start + tid) *
                                                       as_row_floats +
                                                   ag];
        detail::lds_barrier();
        const uint32_t blk0 = ag * 2u;
        if constexpr (kDeferScale) {
            const float ws_g0 = ws0row[ag];
            const float ws_g1 = ws1row[ag];
            float8_t c0[4];
            float8_t c1[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                c0[t] = float8_t FP8_ZERO8;
                c1[t] = float8_t FP8_ZERO8;
            }
            #pragma unroll
            for (uint32_t bj = 0; bj < 2u; ++bj) {
                const uint32_t blk = blk0 + bj;
                int32x4_t wl0, wh0, wl1, wh1;
                FP8_LOAD4(wb0 + static_cast<size_t>(blk) * kFragBlockBytes, wl0, wh0);
                FP8_LOAD4(wb1 + static_cast<size_t>(blk) * kFragBlockBytes, wl1, wh1);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    int32x4_t al, ah;
                    FP8_LOAD4(arow[t] + static_cast<size_t>(blk) * kFragBlockBytes, al, ah);
                    FP8_WMM4(c0[t], al, ah, wl0, wh0);
                    FP8_WMM4(c1[t], al, ah, wl1, wh1);
                }
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t as_base =
                    wa * 64u + static_cast<uint32_t>(t) * kTileRow + 8u * k_group;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[t][0][j] = __builtin_fmaf(
                        c0[t][j], ws_g0 * s_as[ag & 1u][as_base + static_cast<uint32_t>(j)],
                        acc[t][0][j]);
                    acc[t][1][j] = __builtin_fmaf(
                        c1[t][j], ws_g1 * s_as[ag & 1u][as_base + static_cast<uint32_t>(j)],
                        acc[t][1][j]);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t bj = 0; bj < 2u; ++bj) {
                const uint32_t blk = blk0 + bj;
                int32x4_t wl0, wh0, wl1, wh1;
                FP8_LOAD4(wb0 + static_cast<size_t>(blk) * kFragBlockBytes, wl0, wh0);
                FP8_LOAD4(wb1 + static_cast<size_t>(blk) * kFragBlockBytes, wl1, wh1);
                const float ws_b0 = ws0row[(blk >> scale_col_shift)];
                const float ws_b1 = ws1row[(blk >> scale_col_shift)];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    int32x4_t al, ah;
                    FP8_LOAD4(arow[t] + static_cast<size_t>(blk) * kFragBlockBytes, al, ah);
                    const uint32_t as_base =
                        wa * 64u + static_cast<uint32_t>(t) * kTileRow + 8u * k_group;
                    float8_t c0 = float8_t FP8_ZERO8;
                    float8_t c1 = float8_t FP8_ZERO8;
                    FP8_WMM4(c0, al, ah, wl0, wh0);
                    FP8_WMM4(c1, al, ah, wl1, wh1);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[t][0][j] = __builtin_fmaf(
                            c0[j], ws_b0 * s_as[ag & 1u][as_base + static_cast<uint32_t>(j)],
                            acc[t][0][j]);
                        acc[t][1][j] = __builtin_fmaf(
                            c1[j], ws_b1 * s_as[ag & 1u][as_base + static_cast<uint32_t>(j)],
                            acc[t][1][j]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t o_self = (nt == 0) ? o_nt0 : o_nt1;
            const uint32_t r_base = row_base + static_cast<uint32_t>(t) * kTileRow + 8u * k_group;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t r = r_base + static_cast<uint32_t>(j);
                const float v = acc[t][nt][j];
                const size_t out_idx = static_cast<size_t>(r) * output_row_stride + o_self;
                if (output_dtype == static_cast<uint32_t>(Fp8FinegrainedGemmOutputDType::BF16)) {
                    static_cast<::shelf::bf16_t*>(output)[out_idx] =
                        ::shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
                } else {
                    static_cast<float*>(output)[out_idx] = v;
                }
            }
        }
    }
}

template <int MB, int kSplit>
__global__ void __launch_bounds__(kThreadsPerBlock * kSplit)
gemm_fp8_finegrained_w8a8_splitk_kernel(
    const uint8_t* __restrict__ weight_codes,
    const float* __restrict__ weight_scales,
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
    const uint32_t output_row_stride,
    const uint32_t w_scale_shift) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m_lane = lane & 15u;
    const uint32_t k_group = lane >> 4u;

    const uint32_t out_start = blockIdx.x * kTileOut;
    const uint32_t row_start = blockIdx.y * (MB * kTileRow);
    if (out_start >= out_features || row_start >= rows)
        return;

    const bool out_valid = out_start + m_lane < out_features;
    const uint32_t o_self = out_start + m_lane;

    const uint8_t* wrow = weight_codes +
        static_cast<size_t>(out_start >> 4) * (static_cast<size_t>(k_padded) * 16u) +
        lane * kFragLaneBytes;
    const float* wsrow = weight_scales +
        static_cast<size_t>(o_self >> 7) * (weight_scale_stride / 4u);

    const uint8_t* arow[MB];
    #pragma unroll
    for (int t = 0; t < MB; ++t) {
        arow[t] = activation_codes +
            (static_cast<size_t>(row_start >> 4) + static_cast<size_t>(t)) *
                (static_cast<size_t>(activation_code_stride) * 16u) +
            lane * kFragLaneBytes;
    }

    __shared__ float as_smem[kSplit][2u * MB * 8u];
    __shared__ float red[kSplit][MB][8][32];

    float8_t acc[MB];
    #pragma unroll
    for (int t = 0; t < MB; ++t)
        acc[t] = float8_t FP8_ZERO8;

    const uint32_t groups = k_padded >> 7;
    const uint32_t ag_start = (groups * warp) / static_cast<uint32_t>(kSplit);
    const uint32_t ag_stop = (groups * (warp + 1u)) / static_cast<uint32_t>(kSplit);
    const uint32_t as_row_floats = activation_scale_stride >> 2u;
    const uint32_t scale_col_shift = w_scale_shift - 1u;

    if (MB == 1 && scale_col_shift == 1u) {
        const uint32_t r_base = row_start + 8u * k_group;
        const bool k_group_live = r_base < rows;
        const bool row_lane_valid = (row_start + m_lane) < rows;
        for (uint32_t ag = ag_start; ag < ag_stop; ++ag) {
            const uint32_t blk0 = ag * 2u;
            const float ws = out_valid ? wsrow[ag] : 0.0f;
            float8_t c = float8_t FP8_ZERO8;
            #pragma unroll
            for (uint32_t bj = 0; bj < 2u; ++bj) {
                const uint32_t blk = blk0 + bj;
                const uint8_t* wp = wrow + static_cast<size_t>(blk) * kFragBlockBytes;
                int32x4_t wl = {0, 0, 0, 0};
                int32x4_t wh = {0, 0, 0, 0};
                if (out_valid) {
                    FP8_LOAD4(wp, wl, wh);
                }
                int32x4_t al = {0, 0, 0, 0};
                int32x4_t ah = {0, 0, 0, 0};
                if (row_lane_valid) {
                    const uint8_t* ap = arow[0] + static_cast<size_t>(blk) * kFragBlockBytes;
                    FP8_LOAD4(ap, al, ah);
                }
                FP8_WMM4(c, al, ah, wl, wh);
            }
            if (k_group_live) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t rr = r_base + static_cast<uint32_t>(j);
                    if (rr < rows) {
                        const float as_v = activation_scales[static_cast<size_t>(rr) * as_row_floats + ag];
                        acc[0][j] = __builtin_fmaf(c[j], ws * as_v, acc[0][j]);
                    }
                }
            }
        }
    } else {
        for (uint32_t ag = ag_start; ag < ag_stop; ++ag) {
            for (uint32_t s = lane; s < 2u * MB * 8u; s += 32u) {
                const uint32_t kg = s / (MB * 8u);
                const uint32_t t = (s >> 3u) % MB;
                const uint32_t j = s & 7u;
                const uint32_t rr = row_start + t * kTileRow + 8u * kg + j;
                as_smem[warp][s] = (rr < rows)
                    ? activation_scales[static_cast<size_t>(rr) * as_row_floats + ag]
                    : 0.0f;
            }
            __syncwarp();
            const uint32_t blk0 = ag * 2u;
            #pragma unroll
            for (uint32_t bj = 0; bj < 2u; ++bj) {
                const uint32_t blk = blk0 + bj;
                const uint8_t* wp = wrow + static_cast<size_t>(blk) * kFragBlockBytes;
                int32x4_t wl = {0, 0, 0, 0};
                int32x4_t wh = {0, 0, 0, 0};
                float ws = 0.0f;
                if (out_valid) {
                    FP8_LOAD4(wp, wl, wh);
                    ws = wsrow[(blk >> scale_col_shift)];
                }
                #pragma unroll
                for (int t = 0; t < MB; ++t) {
                    int32x4_t al = {0, 0, 0, 0};
                    int32x4_t ah = {0, 0, 0, 0};
                    const uint8_t* ap = arow[t] + static_cast<size_t>(blk) * kFragBlockBytes;
                    if ((row_start + static_cast<uint32_t>(t) * kTileRow + m_lane) < rows) {
                        FP8_LOAD4(ap, al, ah);
                    }
                    float8_t c = float8_t FP8_ZERO8;
                    FP8_WMM4(c, al, ah, wl, wh);
                    const uint32_t as_slot = (k_group * MB + static_cast<uint32_t>(t)) * 8u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[t][j] = __builtin_fmaf(
                            c[j], ws * as_smem[warp][as_slot + static_cast<uint32_t>(j)], acc[t][j]);
                }
            }
            __syncwarp();
        }
    }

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
            const float v = s[j];
            const size_t out_idx = static_cast<size_t>(r) * output_row_stride + o_self;
            if (output_dtype == static_cast<uint32_t>(Fp8FinegrainedGemmOutputDType::BF16)) {
                static_cast<::shelf::bf16_t*>(output)[out_idx] =
                    ::shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
            } else {
                static_cast<float*>(output)[out_idx] = v;
            }
        }
    }
}

template <int kSplit>
__global__ void __launch_bounds__(kThreadsPerBlock * kSplit)
gemm_fp8_finegrained_w8a8_qkv_bf16_kernel(
    const uint8_t* __restrict__ w0_codes,
    const float* __restrict__ w0_scales,
    uint32_t t0,
    uint32_t w0_scale_stride,
    ::shelf::bf16_t* __restrict__ out0,
    uint32_t out0_stride,
    const uint8_t* __restrict__ w1_codes,
    const float* __restrict__ w1_scales,
    uint32_t t1,
    uint32_t w1_scale_stride,
    ::shelf::bf16_t* __restrict__ out1,
    uint32_t out1_stride,
    const uint8_t* __restrict__ w2_codes,
    const float* __restrict__ w2_scales,
    uint32_t t2,
    uint32_t w2_scale_stride,
    ::shelf::bf16_t* __restrict__ out2,
    uint32_t out2_stride,
    const uint8_t* __restrict__ activation_codes,
    const float* __restrict__ activation_scales,
    uint32_t rows,
    uint32_t k_padded,
    uint32_t activation_code_stride,
    uint32_t activation_scale_stride) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m_lane = lane & 15u;
    const uint32_t k_group = lane >> 4u;
    const uint32_t bx = blockIdx.x;
    const uint32_t row_start = blockIdx.y * kTileRow;
    if (row_start >= rows) return;

    const uint8_t* w_codes;
    const float* w_scales;
    uint32_t w_scale_stride;
    ::shelf::bf16_t* out_ptr;
    uint32_t out_stride;
    uint32_t local_tile;
    if (bx < t0) {
        w_codes = w0_codes;
        w_scales = w0_scales;
        w_scale_stride = w0_scale_stride;
        out_ptr = out0;
        out_stride = out0_stride;
        local_tile = bx;
    } else if (bx < t0 + t1) {
        w_codes = w1_codes;
        w_scales = w1_scales;
        w_scale_stride = w1_scale_stride;
        out_ptr = out1;
        out_stride = out1_stride;
        local_tile = bx - t0;
    } else if (bx < t0 + t1 + t2) {
        w_codes = w2_codes;
        w_scales = w2_scales;
        w_scale_stride = w2_scale_stride;
        out_ptr = out2;
        out_stride = out2_stride;
        local_tile = bx - t0 - t1;
    } else {
        return;
    }

    const uint32_t out_start = local_tile * kTileOut;
    const uint32_t o_self = out_start + m_lane;
    const uint8_t* wrow = w_codes +
        static_cast<size_t>(local_tile) * (static_cast<size_t>(k_padded) * 16u) +
        lane * kFragLaneBytes;
    const float* wsrow = w_scales +
        static_cast<size_t>(o_self >> 7) * (w_scale_stride >> 2u);
    const uint8_t* arow = activation_codes +
        static_cast<size_t>(row_start >> 4) * (static_cast<size_t>(activation_code_stride) * 16u) +
        lane * kFragLaneBytes;

    float8_t acc = float8_t FP8_ZERO8;
    const uint32_t groups = k_padded >> 7;
    const uint32_t ag_start = (groups * warp) / static_cast<uint32_t>(kSplit);
    const uint32_t ag_stop = (groups * (warp + 1u)) / static_cast<uint32_t>(kSplit);
    const uint32_t as_row_floats = activation_scale_stride >> 2u;
    const uint32_t r_base = row_start + 8u * k_group;
    const bool k_group_live = r_base < rows;
    const bool row_lane_valid = (row_start + m_lane) < rows;

    for (uint32_t ag = ag_start; ag < ag_stop; ++ag) {
        const uint32_t blk0 = ag * 2u;
        const float ws = wsrow[ag];
        float8_t c = float8_t FP8_ZERO8;
        #pragma unroll
        for (uint32_t bj = 0; bj < 2u; ++bj) {
            const uint32_t blk = blk0 + bj;
            int32x4_t wl, wh;
            FP8_LOAD4(wrow + static_cast<size_t>(blk) * kFragBlockBytes, wl, wh);
            int32x4_t al = {0, 0, 0, 0};
            int32x4_t ah = {0, 0, 0, 0};
            if (row_lane_valid) {
                FP8_LOAD4(arow + static_cast<size_t>(blk) * kFragBlockBytes, al, ah);
            }
            FP8_WMM4(c, al, ah, wl, wh);
        }
        if (k_group_live) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t rr = r_base + static_cast<uint32_t>(j);
                if (rr < rows) {
                    const float as_v = activation_scales[static_cast<size_t>(rr) * as_row_floats + ag];
                    acc[j] = __builtin_fmaf(c[j], ws * as_v, acc[j]);
                }
            }
        }
    }

    if constexpr (kSplit == 1) {
        if (!k_group_live) return;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t r = r_base + static_cast<uint32_t>(j);
            if (r < rows) {
                out_ptr[static_cast<size_t>(r) * out_stride + o_self] =
                    ::shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(acc[j]))};
            }
        }
    } else {
        __shared__ float red[kSplit][8][32];
        #pragma unroll
        for (int j = 0; j < 8; ++j) red[warp][j][lane] = acc[j];
        detail::lds_barrier();
        if (warp != 0u || !k_group_live) return;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t r = r_base + static_cast<uint32_t>(j);
            if (r >= rows) continue;
            float s = red[0][j][lane];
            #pragma unroll
            for (int w = 1; w < kSplit; ++w) s += red[w][j][lane];
            out_ptr[static_cast<size_t>(r) * out_stride + o_self] =
                ::shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(s))};
        }
    }
}

__device__ __forceinline__ float fp8_round_to_bf16_f32(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        u = ((u & 0x007FFFFFu) != 0u) ? 0x7FC00000u : (u & 0xFF800000u);
        return __uint_as_float(u);
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float fp8_swiglu_rounded_f32(float gate, float up) {
    const float g = fp8_round_to_bf16_f32(gate);
    const float u = fp8_round_to_bf16_f32(up);
    const float sigmoid = 1.0f / (1.0f + expf(-g));
    const float silu = fp8_round_to_bf16_f32(g * sigmoid);
    return fp8_round_to_bf16_f32(silu * u);
}

template <int kSplit>
__global__ void __launch_bounds__(kThreadsPerBlock * kSplit)
gemm_fp8_finegrained_w8a8_gate_up_swiglu_bf16_kernel(
    const uint8_t* __restrict__ gate_codes,
    const float* __restrict__ gate_scales,
    uint32_t gate_scale_stride,
    const uint8_t* __restrict__ up_codes,
    const float* __restrict__ up_scales,
    uint32_t up_scale_stride,
    const uint8_t* __restrict__ activation_codes,
    const float* __restrict__ activation_scales,
    ::shelf::bf16_t* __restrict__ output,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t activation_code_stride,
    uint32_t activation_scale_stride,
    uint32_t output_row_stride) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m_lane = lane & 15u;
    const uint32_t k_group = lane >> 4u;
    const uint32_t out_start = blockIdx.x * kTileOut;
    const uint32_t row_start = blockIdx.y * kTileRow;
    if (out_start >= out_features || row_start >= rows) return;

    const uint32_t o_self = out_start + m_lane;
    const size_t w_off =
        static_cast<size_t>(blockIdx.x) * (static_cast<size_t>(k_padded) * 16u) +
        lane * kFragLaneBytes;
    const uint8_t* gwrow = gate_codes + w_off;
    const uint8_t* uwrow = up_codes + w_off;
    const float* gwsrow = gate_scales + static_cast<size_t>(o_self >> 7) * (gate_scale_stride >> 2u);
    const float* uwsrow = up_scales + static_cast<size_t>(o_self >> 7) * (up_scale_stride >> 2u);
    const uint8_t* arow = activation_codes +
        static_cast<size_t>(row_start >> 4) * (static_cast<size_t>(activation_code_stride) * 16u) +
        lane * kFragLaneBytes;

    float8_t acc_g = float8_t FP8_ZERO8;
    float8_t acc_u = float8_t FP8_ZERO8;
    const uint32_t groups = k_padded >> 7;
    const uint32_t ag_start = (groups * warp) / static_cast<uint32_t>(kSplit);
    const uint32_t ag_stop = (groups * (warp + 1u)) / static_cast<uint32_t>(kSplit);
    const uint32_t as_row_floats = activation_scale_stride >> 2u;
    const uint32_t r_base = row_start + 8u * k_group;
    const bool k_group_live = r_base < rows;
    const bool row_lane_valid = (row_start + m_lane) < rows;

    for (uint32_t ag = ag_start; ag < ag_stop; ++ag) {
        const uint32_t blk0 = ag * 2u;
        const float gws = gwsrow[ag];
        const float uws = uwsrow[ag];
        float8_t cg = float8_t FP8_ZERO8;
        float8_t cu = float8_t FP8_ZERO8;
        #pragma unroll
        for (uint32_t bj = 0; bj < 2u; ++bj) {
            const uint32_t blk = blk0 + bj;
            int32x4_t al = {0, 0, 0, 0};
            int32x4_t ah = {0, 0, 0, 0};
            if (row_lane_valid) {
                FP8_LOAD4(arow + static_cast<size_t>(blk) * kFragBlockBytes, al, ah);
            }
            int32x4_t wl, wh;
            FP8_LOAD4(gwrow + static_cast<size_t>(blk) * kFragBlockBytes, wl, wh);
            FP8_WMM4(cg, al, ah, wl, wh);
            FP8_LOAD4(uwrow + static_cast<size_t>(blk) * kFragBlockBytes, wl, wh);
            FP8_WMM4(cu, al, ah, wl, wh);
        }
        if (k_group_live) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t rr = r_base + static_cast<uint32_t>(j);
                if (rr < rows) {
                    const float as_v = activation_scales[static_cast<size_t>(rr) * as_row_floats + ag];
                    acc_g[j] = __builtin_fmaf(cg[j], gws * as_v, acc_g[j]);
                    acc_u[j] = __builtin_fmaf(cu[j], uws * as_v, acc_u[j]);
                }
            }
        }
    }

    if constexpr (kSplit == 1) {
        if (!k_group_live) return;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t r = r_base + static_cast<uint32_t>(j);
            if (r < rows) {
                const float v = fp8_swiglu_rounded_f32(acc_g[j], acc_u[j]);
                output[static_cast<size_t>(r) * output_row_stride + o_self] =
                    ::shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
            }
        }
    } else {
        __shared__ float red[2][kSplit][8][32];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            red[0][warp][j][lane] = acc_g[j];
            red[1][warp][j][lane] = acc_u[j];
        }
        detail::lds_barrier();
        if (warp != 0u || !k_group_live) return;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t r = r_base + static_cast<uint32_t>(j);
            if (r >= rows) continue;
            float sg = red[0][0][j][lane];
            float su = red[1][0][j][lane];
            #pragma unroll
            for (int w = 1; w < kSplit; ++w) {
                sg += red[0][w][j][lane];
                su += red[1][w][j][lane];
            }
            const float v = fp8_swiglu_rounded_f32(sg, su);
            output[static_cast<size_t>(r) * output_row_stride + o_self] =
                ::shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
        }
    }
}

#define FP8_MB_LAUNCH(MB)                                                      \
    do {                                                                        \
        const dim3 grid((out_features + kTileOut - 1u) / kTileOut,              \
                        (rows + (MB) * kTileRow - 1u) / ((MB) * kTileRow), 1);  \
        const std::size_t shared_needed =                                       \
            sizeof(float) * 2u * (MB) * 8u;                                     \
        gemm_fp8_finegrained_w8a8_wmma_kernel<(MB)>                             \
            <<<grid, kThreadsPerBlock, shared_needed, stream>>>(                 \
                weight_codes, weight_scales, acodes, activation_scales,          \
                output, static_cast<uint32_t>(output_dtype), rows,               \
                out_features, k_padded, weight_scale_stride_bytes,              \
                activation_code_stride_bytes, activation_scale_stride_bytes,     \
                output_row_stride, w_scale_shift);                              \
        return hipGetLastError();                                               \
    } while (0)

template <int MB, int SPLIT>
hipError_t launch_splitk_impl(
    const uint8_t* weight_codes,
    const float* weight_scales,
    const uint8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Fp8FinegrainedGemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream,
    uint32_t w_scale_shift) {
    const dim3 grid((out_features + kTileOut - 1u) / kTileOut,
                    (rows + MB * kTileRow - 1u) / (MB * kTileRow), 1);
    gemm_fp8_finegrained_w8a8_splitk_kernel<MB, SPLIT>
        <<<grid, kThreadsPerBlock * SPLIT, 0, stream>>>(
            weight_codes, weight_scales, activation_codes, activation_scales, output,
            static_cast<uint32_t>(output_dtype), rows, out_features, k_padded,
            weight_scale_stride_bytes, activation_code_stride_bytes,
            activation_scale_stride_bytes, output_row_stride, w_scale_shift);
    return hipGetLastError();
}

}  // namespace

bool fp8_splitk_supported(uint32_t rows, uint32_t out_features, uint32_t k_padded) {
    return rows >= 1u && rows <= kFp8FinegrainedGemmSplitKMaxRows && out_features != 0u &&
           (k_padded & 127u) == 0u;
}

hipError_t launch_gemm_fp8_finegrained_w8a8_splitk(
    uint32_t split_k,
    const uint8_t* weight_codes,
    const float* weight_scales,
    const int8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Fp8FinegrainedGemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream,
    uint32_t weight_scale_group,
    uint32_t split_mb) {
    if (rows == 0u || out_features == 0u || k_padded == 0u)
        return hipSuccess;
    if (!fp8_splitk_supported(rows, out_features, k_padded))
        return hipErrorNotSupported;
    uint32_t w_scale_shift = 2u;
    if (weight_scale_group == 128u) w_scale_shift = 2u;
    else if (weight_scale_group == 64u) w_scale_shift = 1u;
    else return hipErrorNotSupported;

    const auto* acodes = reinterpret_cast<const uint8_t*>(activation_codes);
    const bool mb2 = split_mb == 2u ||
        (split_mb == 0u && rows > 32u && out_features >= 1024u);
#define FP8_SPLIT_RETURN(MB, SPLIT)                                             \
    return launch_splitk_impl<MB, SPLIT>(                                       \
        weight_codes, weight_scales, acodes, activation_scales, output,         \
        output_dtype, rows, out_features, k_padded, weight_scale_stride_bytes,  \
        activation_code_stride_bytes, activation_scale_stride_bytes,            \
        output_row_stride, stream, w_scale_shift)
    if (mb2) {
        switch (split_k) {
        case 2u: FP8_SPLIT_RETURN(2, 2);
        case 4u: FP8_SPLIT_RETURN(2, 4);
        case 8u: FP8_SPLIT_RETURN(2, 8);
        default: return hipErrorInvalidValue;
        }
    }
    switch (split_k) {
    case 2u: FP8_SPLIT_RETURN(1, 2);
    case 4u: FP8_SPLIT_RETURN(1, 4);
    case 8u: FP8_SPLIT_RETURN(1, 8);
    case 16u: FP8_SPLIT_RETURN(1, 16);
    default: return hipErrorInvalidValue;
    }
#undef FP8_SPLIT_RETURN
    return hipErrorInvalidValue;
}

namespace {

hipError_t launch_gemm_fp8_finegrained_w8a8_wmma_impl(
    const Fp8FinegrainedGemmConfig& config,
    const uint8_t* weight_codes,
    const float* weight_scales,
    const int8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Fp8FinegrainedGemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream,
    uint32_t weight_scale_group) {
    if (rows == 0 || out_features == 0 || k_padded == 0)
        return hipSuccess;
    if ((k_padded % 128u) != 0u)
        return hipErrorNotSupported;
    uint32_t w_scale_shift = 2u;
    if (weight_scale_group == 128u) w_scale_shift = 2u;
    else if (weight_scale_group == 64u) w_scale_shift = 1u;
    else return hipErrorNotSupported;
    const auto* acodes = reinterpret_cast<const uint8_t*>(activation_codes);
    if (config.id == Fp8FinegrainedGemmConfigId::SplitK) {
        const hipError_t split_error = launch_gemm_fp8_finegrained_w8a8_splitk(
            config.split_k, weight_codes, weight_scales, activation_codes, activation_scales,
            output, output_dtype, rows, out_features, k_padded, weight_scale_stride_bytes,
            activation_code_stride_bytes, activation_scale_stride_bytes, output_row_stride,
            stream, weight_scale_group, config.split_mb);
        if (split_error != hipErrorNotSupported)
            return split_error;
    }
    if (config.id == Fp8FinegrainedGemmConfigId::Prefill2D) {
        if ((rows % (16u * kTileRow)) != 0u ||
            (out_features % k2dOutBlock) != 0u ||
            (k_padded % kFp8FinegrainedGemmPrefill2dKChunk) != 0u)
            return hipErrorNotSupported;
        if ((out_features % k2dOutBlockWide) == 0u) {
            const uint32_t gy2d = rows / (8u * kTileRow);
            static const uint32_t swz_g = []() -> uint32_t {
                const char* e = std::getenv("SHELF_GEMM2D_GROUP");
                if (e == nullptr || e[0] == '\0') return 4u;
                const int v = std::atoi(e);
                return (v >= 1 && v <= 64) ? static_cast<uint32_t>(v) : 4u;
            }();
            const uint32_t gs = (gy2d % swz_g == 0u) ? swz_g : 1u;
            const dim3 grid(out_features / k2dOutBlockWide, rows / (8u * kTileRow), 1);
            if (w_scale_shift == 2u) {
                gemm_fp8_finegrained_w8a8_wmma_prefill_2d_wide_kernel<true>
                    <<<grid, k2dThreads, 0, stream>>>(
                        weight_codes, weight_scales, acodes, activation_scales, output,
                        static_cast<uint32_t>(output_dtype), rows, out_features, k_padded,
                        weight_scale_stride_bytes, activation_code_stride_bytes,
                        activation_scale_stride_bytes, output_row_stride, w_scale_shift, gs);
            } else {
                gemm_fp8_finegrained_w8a8_wmma_prefill_2d_wide_kernel<false>
                    <<<grid, k2dThreads, 0, stream>>>(
                        weight_codes, weight_scales, acodes, activation_scales, output,
                        static_cast<uint32_t>(output_dtype), rows, out_features, k_padded,
                        weight_scale_stride_bytes, activation_code_stride_bytes,
                        activation_scale_stride_bytes, output_row_stride, w_scale_shift, gs);
            }
            return hipGetLastError();
        }
        const dim3 grid(out_features / k2dOutBlock, rows / (16u * kTileRow), 1);
        constexpr std::size_t shared_needed = sizeof(float) * 512u;
        gemm_fp8_finegrained_w8a8_wmma_prefill_2d_kernel<false>
            <<<grid, k2dThreads, shared_needed, stream>>>(
                weight_codes, weight_scales, acodes, activation_scales, output,
                static_cast<uint32_t>(output_dtype), rows, out_features, k_padded,
                weight_scale_stride_bytes, activation_code_stride_bytes,
                activation_scale_stride_bytes, output_row_stride, w_scale_shift);
        return hipGetLastError();
    }
    switch (config.id) {
    case Fp8FinegrainedGemmConfigId::RowBlock4:
        FP8_MB_LAUNCH(4);
    case Fp8FinegrainedGemmConfigId::RowBlock2:
        FP8_MB_LAUNCH(2);
    case Fp8FinegrainedGemmConfigId::RowBlock1:
    default:
        FP8_MB_LAUNCH(1);
    }
}

#undef FP8_MB_LAUNCH
#undef FP8_WMM4
#undef FP8_LOAD4
#undef FP8_ZERO8

}  // namespace

hipError_t launch_gemm_fp8_finegrained_w8a8_wmma(
    const Fp8FinegrainedGemmConfig& config,
    const uint8_t* weight_codes,
    const float* weight_scales,
    const int8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Fp8FinegrainedGemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream,
    uint32_t weight_scale_group) {
    return launch_gemm_fp8_finegrained_w8a8_wmma_impl(
        config, weight_codes, weight_scales, activation_codes, activation_scales, output,
        output_dtype, rows, out_features, k_padded, weight_scale_stride_bytes,
        activation_code_stride_bytes, activation_scale_stride_bytes, output_row_stride,
        stream, weight_scale_group);
}

hipError_t launch_gemm_fp8_finegrained_w8a8_wmma_auto(
    const Fp8FinegrainedGemmConfig& config,
    const uint8_t* weight_codes,
    const float* weight_scales,
    const int8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Fp8FinegrainedGemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream,
    uint32_t weight_scale_group) {
    return launch_gemm_fp8_finegrained_w8a8_wmma(
        config, weight_codes, weight_scales, activation_codes, activation_scales, output,
        output_dtype, rows, out_features, k_padded, weight_scale_stride_bytes,
        activation_code_stride_bytes, activation_scale_stride_bytes, output_row_stride,
        stream, weight_scale_group);
}

hipError_t launch_gemm_fp8_finegrained_w8a8_grouped(
    const uint8_t* weight_codes,
    const float* weight_scales,
    const uint8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Fp8FinegrainedGemmOutputDType output_dtype,
    uint32_t out_features,
    uint32_t k_padded,
    uint64_t codes_batch_stride_bytes,
    uint64_t scales_batch_stride_bytes,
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
    if (weight_codes == nullptr || weight_scales == nullptr ||
        activation_codes == nullptr || activation_scales == nullptr || output == nullptr ||
        group_expert == nullptr || group_rows == nullptr || group_count == nullptr) {
        return hipErrorInvalidValue;
    }
    if (out_features == 0u || (out_features & 15u) != 0u) return hipErrorInvalidValue;
    if (k_padded == 0u || (k_padded & 127u) != 0u) return hipErrorInvalidValue;
    if (codes_batch_stride_bytes <
        static_cast<uint64_t>(out_features) * k_padded) {
        return hipErrorInvalidValue;
    }
    if (weight_scale_stride_bytes != (k_padded >> 7) * sizeof(float))
        return hipErrorInvalidValue;
    if (scales_batch_stride_bytes <
        static_cast<uint64_t>(out_features >> 7) * weight_scale_stride_bytes) {
        return hipErrorInvalidValue;
    }
    if (activation_code_stride_bytes < k_padded ||
        (activation_code_stride_bytes & 15u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (activation_scale_stride_bytes < 4u ||
        (activation_scale_stride_bytes & 15u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (output_row_stride < out_features) return hipErrorInvalidValue;
    if (group_capacity == 0u || group_capacity > 65535u) return hipErrorInvalidValue;

    const dim3 grid(out_features / kTileOut, group_capacity, 1);
    gemm_fp8_finegrained_w8a8_grouped_kernel<<<grid, kThreadsPerBlock, 0, stream>>>(
        weight_codes, weight_scales, activation_codes, activation_scales, output,
        static_cast<uint32_t>(output_dtype), out_features, k_padded,
        codes_batch_stride_bytes, scales_batch_stride_bytes, weight_scale_stride_bytes,
        activation_code_stride_bytes, activation_scale_stride_bytes, output_row_stride,
        group_expert, group_rows, group_row_base, group_count);
    return hipGetLastError();
}

hipError_t launch_gemm_fp8_finegrained_w8a8_qkv_bf16(
    const uint8_t* w0_codes,
    const float* w0_scales,
    uint32_t n0,
    uint32_t w0_scale_stride_bytes,
    bf16_t* out0,
    uint32_t out0_row_stride,
    const uint8_t* w1_codes,
    const float* w1_scales,
    uint32_t n1,
    uint32_t w1_scale_stride_bytes,
    bf16_t* out1,
    uint32_t out1_row_stride,
    const uint8_t* w2_codes,
    const float* w2_scales,
    uint32_t n2,
    uint32_t w2_scale_stride_bytes,
    bf16_t* out2,
    uint32_t out2_row_stride,
    const int8_t* activation_codes,
    const float* activation_scales,
    uint32_t rows,
    uint32_t k_padded,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    hipStream_t stream) {
    if (rows == 0u || k_padded == 0u) return hipSuccess;
    if ((k_padded & 127u) != 0u || (n0 & 15u) != 0u || (n1 & 15u) != 0u || (n2 & 15u) != 0u) {
        return hipErrorNotSupported;
    }
    const uint32_t scale_bytes = (k_padded >> 7u) * sizeof(float);
    const auto valid = [scale_bytes](uint32_t n, const uint8_t* codes, const float* scales,
                                     uint32_t stride, const bf16_t* out, uint32_t out_stride) {
        return n == 0u || (codes && scales && out && out_stride >= n &&
                          stride >= scale_bytes && (stride & 3u) == 0u);
    };
    if (!activation_codes || !activation_scales ||
        activation_code_stride_bytes < k_padded || (activation_code_stride_bytes & 15u) ||
        activation_scale_stride_bytes < scale_bytes || (activation_scale_stride_bytes & 3u) ||
        !valid(n0, w0_codes, w0_scales, w0_scale_stride_bytes, out0, out0_row_stride) ||
        !valid(n1, w1_codes, w1_scales, w1_scale_stride_bytes, out1, out1_row_stride) ||
        !valid(n2, w2_codes, w2_scales, w2_scale_stride_bytes, out2, out2_row_stride))
        return hipErrorInvalidValue;
    const uint32_t t0 = n0 >> 4u;
    const uint32_t t1 = n1 >> 4u;
    const uint32_t t2 = n2 >> 4u;
    const uint32_t total_tiles = t0 + t1 + t2;
    if (total_tiles == 0u) return hipSuccess;
    const uint32_t row_blocks = (rows + kTileRow - 1u) / kTileRow;
    const uint32_t base_waves = total_tiles * row_blocks;
    const uint32_t groups = k_padded >> 7u;
    uint32_t split = 1u;
    if (base_waves < kFp8FinegrainedGemmWaveSlots) {
        uint32_t target = (kFp8FinegrainedGemmWaveSlots + base_waves - 1u) / base_waves;
        uint32_t max_sp = groups >= 8u ? 8u : (groups >= 4u ? 4u : (groups >= 2u ? 2u : 1u));
        if (target >= 8u && max_sp >= 8u) split = 8u;
        else if (target >= 4u && max_sp >= 4u) split = 4u;
        else if (target >= 2u && max_sp >= 2u) split = 2u;
    }
    const dim3 grid(total_tiles, row_blocks, 1);
    const auto* acodes = reinterpret_cast<const uint8_t*>(activation_codes);
    if (split == 8u) {
        gemm_fp8_finegrained_w8a8_qkv_bf16_kernel<8><<<grid, kThreadsPerBlock * 8u, 0, stream>>>(
            w0_codes, w0_scales, t0, w0_scale_stride_bytes, out0, out0_row_stride,
            w1_codes, w1_scales, t1, w1_scale_stride_bytes, out1, out1_row_stride,
            w2_codes, w2_scales, t2, w2_scale_stride_bytes, out2, out2_row_stride,
            acodes, activation_scales, rows, k_padded,
            activation_code_stride_bytes, activation_scale_stride_bytes);
    } else if (split == 4u) {
        gemm_fp8_finegrained_w8a8_qkv_bf16_kernel<4><<<grid, kThreadsPerBlock * 4u, 0, stream>>>(
            w0_codes, w0_scales, t0, w0_scale_stride_bytes, out0, out0_row_stride,
            w1_codes, w1_scales, t1, w1_scale_stride_bytes, out1, out1_row_stride,
            w2_codes, w2_scales, t2, w2_scale_stride_bytes, out2, out2_row_stride,
            acodes, activation_scales, rows, k_padded,
            activation_code_stride_bytes, activation_scale_stride_bytes);
    } else if (split == 2u) {
        gemm_fp8_finegrained_w8a8_qkv_bf16_kernel<2><<<grid, kThreadsPerBlock * 2u, 0, stream>>>(
            w0_codes, w0_scales, t0, w0_scale_stride_bytes, out0, out0_row_stride,
            w1_codes, w1_scales, t1, w1_scale_stride_bytes, out1, out1_row_stride,
            w2_codes, w2_scales, t2, w2_scale_stride_bytes, out2, out2_row_stride,
            acodes, activation_scales, rows, k_padded,
            activation_code_stride_bytes, activation_scale_stride_bytes);
    } else {
        gemm_fp8_finegrained_w8a8_qkv_bf16_kernel<1><<<grid, kThreadsPerBlock, 0, stream>>>(
            w0_codes, w0_scales, t0, w0_scale_stride_bytes, out0, out0_row_stride,
            w1_codes, w1_scales, t1, w1_scale_stride_bytes, out1, out1_row_stride,
            w2_codes, w2_scales, t2, w2_scale_stride_bytes, out2, out2_row_stride,
            acodes, activation_scales, rows, k_padded,
            activation_code_stride_bytes, activation_scale_stride_bytes);
    }
    return hipGetLastError();
}

hipError_t launch_gemm_fp8_finegrained_w8a8_gate_up_swiglu_bf16(
    const uint8_t* gate_codes,
    const float* gate_scales,
    uint32_t gate_scale_stride_bytes,
    const uint8_t* up_codes,
    const float* up_scales,
    uint32_t up_scale_stride_bytes,
    const int8_t* activation_codes,
    const float* activation_scales,
    bf16_t* output,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream) {
    if (rows == 0u || out_features == 0u || k_padded == 0u) return hipSuccess;
    if ((k_padded & 127u) != 0u || (out_features & 15u) != 0u) return hipErrorNotSupported;
    const uint32_t scale_bytes = (k_padded >> 7u) * sizeof(float);
    if (!activation_codes || !activation_scales || !gate_codes || !up_codes ||
        !gate_scales || !up_scales || !output || output_row_stride < out_features ||
        activation_code_stride_bytes < k_padded || (activation_code_stride_bytes & 15u) ||
        activation_scale_stride_bytes < scale_bytes || gate_scale_stride_bytes < scale_bytes ||
        up_scale_stride_bytes < scale_bytes ||
        ((activation_scale_stride_bytes | gate_scale_stride_bytes | up_scale_stride_bytes) & 3u))
        return hipErrorInvalidValue;
    const uint32_t tiles = out_features >> 4u;
    const uint32_t row_blocks = (rows + kTileRow - 1u) / kTileRow;
    const uint32_t base_waves = tiles * row_blocks;
    const uint32_t groups = k_padded >> 7u;
    uint32_t split = 1u;
    if (base_waves < kFp8FinegrainedGemmWaveSlots) {
        uint32_t target = (kFp8FinegrainedGemmWaveSlots + base_waves - 1u) / base_waves;
        uint32_t max_sp = groups >= 4u ? 4u : (groups >= 2u ? 2u : 1u);
        if (target >= 4u && max_sp >= 4u) split = 4u;
        else if (target >= 2u && max_sp >= 2u) split = 2u;
    }
    const dim3 grid(tiles, row_blocks, 1);
    const auto* acodes = reinterpret_cast<const uint8_t*>(activation_codes);
    if (split == 4u) {
        gemm_fp8_finegrained_w8a8_gate_up_swiglu_bf16_kernel<4><<<grid, kThreadsPerBlock * 4u, 0, stream>>>(
            gate_codes, gate_scales, gate_scale_stride_bytes,
            up_codes, up_scales, up_scale_stride_bytes,
            acodes, activation_scales, output, rows, out_features, k_padded,
            activation_code_stride_bytes, activation_scale_stride_bytes,
            output_row_stride);
    } else if (split == 2u) {
        gemm_fp8_finegrained_w8a8_gate_up_swiglu_bf16_kernel<2><<<grid, kThreadsPerBlock * 2u, 0, stream>>>(
            gate_codes, gate_scales, gate_scale_stride_bytes,
            up_codes, up_scales, up_scale_stride_bytes,
            acodes, activation_scales, output, rows, out_features, k_padded,
            activation_code_stride_bytes, activation_scale_stride_bytes,
            output_row_stride);
    } else {
        gemm_fp8_finegrained_w8a8_gate_up_swiglu_bf16_kernel<1><<<grid, kThreadsPerBlock, 0, stream>>>(
            gate_codes, gate_scales, gate_scale_stride_bytes,
            up_codes, up_scales, up_scale_stride_bytes,
            acodes, activation_scales, output, rows, out_features, k_padded,
            activation_code_stride_bytes, activation_scale_stride_bytes,
            output_row_stride);
    }
    return hipGetLastError();
}

}  // namespace shelf::kernel
