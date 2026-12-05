#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/group_plan.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/core/memory/types.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {
namespace {

using f32x8_t = float __attribute__((ext_vector_type(8)));
using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using int32x8_t = int32_t __attribute__((ext_vector_type(8)));

constexpr uint32_t kOutBlockBase = kExl3W16A16OutBlock;
constexpr uint32_t kRowTile = kExl3W16A16RowTile;
constexpr uint32_t kThreads = kExl3W16A16Threads;
constexpr float kInvSqrt128 = 0.08838834764831844055f;
constexpr uint32_t kXqPitch1 = 144u;    // int8 elements per row for one K chunk
constexpr uint32_t kXqPitch2 = 272u;    // int8 elements per row for two K chunks

__device__ __forceinline__ float bf16_value(const shelf::bf16_t* p) {
    return __uint_as_float(static_cast<uint32_t>(p->data) << 16u);
}

// Lane l of a 16x16 tile holds stream positions 8l..8l+7: output column l % 16 and the consecutive k rows
// 8 * (l / 16) .. +7, which is the lane's WMMA operand fragment as decoded. All offsets are compile time for a given
// BITS (the same decode as the dense kernel). biased[j] = q + 128 in [0, 255].
template <uint32_t RateX2>
__device__ __forceinline__ void decode_biased(const uint32_t* tile, uint32_t lane, uint32_t (&biased)[8], uint32_t rate) {
    constexpr uint32_t BITS = RateX2 / 2u;
    const uint32_t kWords = 4u * rate;
    const uint32_t kBits = 128u * rate;
    constexpr bool kAlignedWindows = RateX2 && (RateX2 % 8u) == 0;
    // The third word is needed when a lane's windows reach past 64 bits of its stream.
    constexpr bool kNeedW2 = kAlignedWindows ? ((((BITS + 16u) % 32u) + 7u * BITS + 16u) > 64u) : true;
    const uint32_t base_bit = (lane * 4u * rate + rate / 2u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;
    const uint32_t w0 = tile[i0];
    const uint32_t w1 = tile[i1];
    const uint32_t w2 = kNeedW2 ? tile[i2] : 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t pos;
        if constexpr (kAlignedWindows) {
            constexpr uint32_t off_c = (BITS + 32u - 16u) % 32u;
            pos = off_c + i * BITS;
        } else {
            pos = off + (i * rate + (rate & 1u)) / 2u;
        }
        const uint32_t e = pos + 16u;
        const uint32_t wl = (e - 1u) >> 5u;
        const uint32_t r = 32u - (e - 32u * wl);
        const uint32_t lo = wl == 0u ? w0 : (wl == 1u ? w1 : w2);
        const uint32_t hi = wl == 0u ? 0u : (wl == 1u ? w0 : w1);
        const uint32_t state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
        biased[i] = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
    }
}

template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2, bool kPairK, bool kNMajor>
__device__ __forceinline__ void gemm_mul24_grouped_body(Exl3GemmArgs args) {
    constexpr uint32_t kOutBlock = kOutBlockBase * kNTiles;
    constexpr uint32_t kNTilesPerBlock = kOutBlock / 16u;
    constexpr uint32_t kRows = kRowTile * kGroups;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4;
    const uint32_t n0 = blockIdx.x * kOutBlock;
    const uint32_t group_index = blockIdx.z;
    uint32_t r0 = 0u;
    uint32_t active_rows = 0u;
    uint32_t group_base = 0u;
    if (!exl3_detail::resolve_group_plan<kGroups>(args, group_index, r0, active_rows, group_base))
        return;

    constexpr uint32_t kXqPitch = kPairK ? kXqPitch2 : kXqPitch1;
    constexpr uint32_t kStageChunks = kPairK ? 2u : 1u;

        __shared__ __align__(16) uint8_t xbuf[kRows * kXqPitch];
    __shared__ __align__(16) float xs[kRows * kStageChunks];
    __shared__ __align__(16) float accum[kRowTile * kOutBlock];

    f32x8_t acc[kGroups][kNTiles];
#pragma unroll
    for (uint32_t g = 0u; g < kGroups; ++g)
#pragma unroll
        for (uint32_t t = 0u; t < kNTiles; ++t) acc[g][t] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint16_t* suh = static_cast<const uint16_t*>(args.suh);
    const uint16_t* svh = static_cast<const uint16_t*>(args.svh);
    const shelf::bf16_t* input = static_cast<const shelf::bf16_t*>(args.input);
    const uint32_t n_tiles_total = args.out_features / 16u;
    const uint32_t* trellis = static_cast<const uint32_t*>(args.trellis);

    uint32_t rate = RateX2;
    if constexpr (RateX2 == 0u) {
        const auto entry = args.expert_rates[args.group_expert[group_index]];
        rate = entry.rate_x2;
        trellis += entry.word_offset;
    }
    const uint32_t k_chunks = args.k / 128u;
    const uint32_t n_tile = blockIdx.x * kNTilesPerBlock + warp * kNTiles;

    auto run_chunks = [&]<uint32_t kNc>(uint32_t first_kc) {
        __syncthreads();
#pragma unroll
        for (uint32_t c = 0u; c < kNc; ++c) {
            const uint32_t k_base = (first_kc + c) * 128u;
            float suh_v[4];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i)
                suh_v[i] = __half2float(__ushort_as_half(suh[k_base + lane * 4u + i]));
#pragma unroll
            for (uint32_t g = 0u; g < kGroups; ++g) {
#pragma unroll
                for (uint32_t ri = 0u; ri < 2u; ++ri) {
                    const uint32_t r = g * kRowTile + warp * 2u + ri;
                    int32_t token = static_cast<int32_t>(r);
                    if (args.row_token != nullptr && r < active_rows)
                        token = args.row_token[group_index * kRowTile + r];
                    if (r >= active_rows || token < 0) {
                        // Nothing to compute: scale 0 (the stale codes are finite and contribute nothing).

                            if (lane == 0u) xs[c * kRows + r] = 0.f;

                        continue;
                    }
                    if (args.pre_rotated_codes != nullptr) {
                        const uint32_t chunks = args.k / 128u;
                        const size_t group_row = static_cast<size_t>(group_base) * kRowTile + r;
                        const uint8_t* src = static_cast<const uint8_t*>(args.pre_rotated_codes) +
                                             group_row * args.k + k_base + lane * 4u;
                        *reinterpret_cast<uint32_t*>(xbuf + r * kXqPitch + c * 128u +
                                                     lane * 4u) =
                            *reinterpret_cast<const uint32_t*>(src);
                        if (lane == 0u)
                            xs[c * kRows + r] = args.pre_rotated_scales[group_row * chunks +
                                                                        first_kc + c];
                        continue;
                    }
                    const uint32_t input_row =
                        args.row_token != nullptr ? static_cast<uint32_t>(token) : r;
                    const shelf::bf16_t* src =
                        input + static_cast<uint64_t>(input_row) * args.input_row_stride +
                        k_base + lane * 4u;
                    float v0 = bf16_value(src + 0) * suh_v[0];
                    float v1 = bf16_value(src + 1) * suh_v[1];
                    float v2 = bf16_value(src + 2) * suh_v[2];
                    float v3 = bf16_value(src + 3) * suh_v[3];
                    exl3_detail::fwht128(v0, v1, v2, v3, lane);
                    v0 *= kInvSqrt128;
                    v1 *= kInvSqrt128;
                    v2 *= kInvSqrt128;
                    v3 *= kInvSqrt128;

                        float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                        peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
                        peak = fmaxf(peak, __shfl_xor(peak, 8, 32));
                        peak = fmaxf(peak, __shfl_xor(peak, 4, 32));
                        peak = fmaxf(peak, __shfl_xor(peak, 2, 32));
                        peak = fmaxf(peak, __shfl_xor(peak, 1, 32));
                        const float scale = peak / 127.0f;
                        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;  // one division per row, not per element
                        auto quant = [&](float v) -> uint32_t {
                            const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
                            return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
                        };
                        const uint32_t packed = quant(v0) | (quant(v1) << 8) | (quant(v2) << 16) | (quant(v3) << 24);
                        *reinterpret_cast<uint32_t*>(xbuf + r * kXqPitch + c * 128u +
                                                     lane * 4u) = packed;
                        if (lane == 0u) xs[c * kRows + r] = scale;

                }
            }
        }
        __syncthreads();

        int32x8_t acci[kGroups][kNTiles];

#pragma unroll
            for (uint32_t g = 0u; g < kGroups; ++g)
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acci[g][t][j] = 0;

        // 整数 3 bpw の短い down 射影は 8 タイルを展開してもレジスターに収まる。
        constexpr uint32_t kTileUnroll = RateX2 == 6u && kNTiles == 2u && !kPairK ? 8u : 2u;
#pragma unroll kTileUnroll
        for (uint32_t ks = 0u; ks < 8u * kNc; ++ks) {
            uint32_t biased[kNTiles][8];
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                const uint32_t* tile =
                    trellis + (kNMajor ? static_cast<uint64_t>(n_tile + t) * (args.k / 16u) + first_kc * 8u + ks
                                         : static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile + t) * (4u * rate);
                decode_biased<RateX2>(tile, lane, biased[t], rate);
            }
#pragma unroll
            for (uint32_t g = 0u; g < kGroups; ++g) {
                if constexpr (kGroups > 1u) {
                    if (g * kRowTile >= active_rows) continue;
                }

                    const int32x2_t b = *reinterpret_cast<const int32x2_t*>(
                        xbuf + (g * kRowTile + lane16) * kXqPitch + ks * 16u + lane_high * 8u);
#pragma unroll
                    for (uint32_t t = 0u; t < kNTiles; ++t) {
                        int32x2_t a;  // four biased bytes per dword, flipped to signed with one xor
                        a[0] = static_cast<int32_t>((biased[t][0] | (biased[t][1] << 8) | (biased[t][2] << 16) |
                                                     (biased[t][3] << 24)) ^ 0x80808080u);
                        a[1] = static_cast<int32_t>((biased[t][4] | (biased[t][5] << 8) | (biased[t][6] << 16) |
                                                     (biased[t][7] << 24)) ^ 0x80808080u);
                        acci[g][t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b,
                                                                                      acci[g][t], false);
                    }

            }

                if ((ks & 7u) == 7u) {
                    const uint32_t c = ks >> 3u;
#pragma unroll
                    for (uint32_t g = 0u; g < kGroups; ++g) {
                        const float row_scale = xs[c * kRows + g * kRowTile + lane16];
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j)
                                acc[g][t][j] += static_cast<float>(acci[g][t][j]) * row_scale;
                    }
#pragma unroll
                    for (uint32_t g = 0u; g < kGroups; ++g)
#pragma unroll
                        for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) acci[g][t][j] = 0;
                }

        }
    };

    if constexpr (kPairK) {
        uint32_t kc = 0u;
        for (; kc + 1u < k_chunks; kc += 2u) run_chunks.template operator()<2u>(kc);
        if (kc < k_chunks) run_chunks.template operator()<1u>(kc);
    } else {
        for (uint32_t kc = 0u; kc < k_chunks; ++kc) run_chunks.template operator()<1u>(kc);
    }

    // Output: H128 over each 128-wide output block, then * svh (mul24 has no codebook bias).
    const float scale = kInvSqrt128 * ::shelf::quantization::exl3::kExl3Int8GridStep;
#pragma unroll
    for (uint32_t g = 0u; g < kGroups; ++g) {
        if constexpr (kGroups > 1u) {
            if (g * kRowTile >= active_rows) continue;
        }
#pragma unroll
        for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j)
                accum[lane16 * kOutBlock + (warp * kNTiles + t) * 16u + lane_high * 8u + j] = acc[g][t][j];
        __syncthreads();
#pragma unroll
        for (uint32_t ri = 0u; ri < 2u; ++ri) {
            const uint32_t r = g * kRowTile + warp * 2u + ri;
            if (r >= active_rows) continue;
#pragma unroll
            for (uint32_t cb = 0u; cb < kNTiles; ++cb) {
                const float* src = accum + (r - g * kRowTile) * kOutBlock + cb * 128u + lane * 4u;
                float v0 = src[0];
                float v1 = src[1];
                float v2 = src[2];
                float v3 = src[3];
                exl3_detail::fwht128(v0, v1, v2, v3, lane);
                const uint32_t col = n0 + cb * 128u + lane * 4u;
                const float y0 = v0 * scale * __half2float(__ushort_as_half(svh[col + 0]));
                const float y1 = v1 * scale * __half2float(__ushort_as_half(svh[col + 1]));
                const float y2 = v2 * scale * __half2float(__ushort_as_half(svh[col + 2]));
                const float y3 = v3 * scale * __half2float(__ushort_as_half(svh[col + 3]));
                const uint64_t out_base = static_cast<uint64_t>(r) * args.output_row_stride + col;
                if (args.output_dtype == 0u) {
                    shelf::bf16_t* dst = static_cast<shelf::bf16_t*>(args.output) + out_base;
                    dst[0] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y0))};
                    dst[1] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y1))};
                    dst[2] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y2))};
                    dst[3] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y3))};
                } else {
                    float* dst = static_cast<float*>(args.output) + out_base;
                    dst[0] = y0;
                    dst[1] = y1;
                    dst[2] = y2;
                    dst[3] = y3;
                }
            }
        }
        if constexpr (kGroups > 1u) {
            __syncthreads();
        }
    }
}

template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2, bool kPairK, bool kNMajor>
__global__ __launch_bounds__(kThreads)

void gemm_mul24_grouped_kernel(Exl3GemmArgs args) {
    gemm_mul24_grouped_body<kGroups, kNTiles, RateX2, kPairK, kNMajor>(args);
}

template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2, bool kPairK, bool kNMajor>
__global__ __launch_bounds__(kThreads)

void gemm_mul24_grouped_kernel_gate(Exl3GemmArgs args) {
    gemm_mul24_grouped_body<kGroups, kNTiles, RateX2, kPairK, kNMajor>(args);
}

template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2, bool kPairK, bool kNMajor = false>
hipError_t launch_one(const Exl3GemmArgs& args, dim3 grid, hipStream_t stream) {
    if constexpr (kNTiles == 1u)
        gemm_mul24_grouped_kernel_gate<kGroups, kNTiles, RateX2, kPairK, kNMajor>
            <<<grid, kThreads, 0, stream>>>(args);
    else
        gemm_mul24_grouped_kernel<kGroups, kNTiles, RateX2, kPairK, kNMajor>
            <<<grid, kThreads, 0, stream>>>(args);
    return hipGetLastError();
}

// The N-major tile order exists only for the 3/4-bit planes the CPU MoE path shares. A
// separate instantiation keeps the canonical kernels' code unchanged.
template <uint32_t kGroups, uint32_t kNTiles, uint32_t RateX2>
hipError_t launch_nmajor(const Exl3GemmArgs& args, dim3 grid, hipStream_t stream, bool pair_k) {
    if constexpr (RateX2 == 6u || RateX2 == 8u)
        return pair_k ? launch_one<kGroups, kNTiles, RateX2, true, true>(args, grid, stream)
                      : launch_one<kGroups, kNTiles, RateX2, false, true>(args, grid, stream);
    else
        return hipErrorInvalidValue;
}

template <uint32_t kGroups, uint32_t kNTiles>
hipError_t launch_bits(const Exl3GemmArgs& args, dim3 grid, hipStream_t stream) {
    // Pairing two K chunks halves the stage barriers. It pays off when the K loop is long
    // and the per-chunk WMMA count is small (gate/up); down has 5 chunks and regresses.
    const bool pair_k = (args.k / 128u) >= 8u;
#define SHELF_MUL24_BITS(B) \
    case B: \
        if (args.nmajor) return launch_nmajor<kGroups, kNTiles, B>(args, grid, stream, pair_k); \
        return pair_k ? launch_one<kGroups, kNTiles, B, true>(args, grid, stream) \
                      : launch_one<kGroups, kNTiles, B, false>(args, grid, stream);
    switch (args.expert_rates ? 0u : 2u * args.ka + args.half) {
        SHELF_MUL24_BITS(0u);
        SHELF_MUL24_BITS(2u);
        SHELF_MUL24_BITS(4u);
        SHELF_MUL24_BITS(5u);
        SHELF_MUL24_BITS(6u);
        SHELF_MUL24_BITS(7u);
        SHELF_MUL24_BITS(8u);
        SHELF_MUL24_BITS(9u);
        SHELF_MUL24_BITS(10u);
        SHELF_MUL24_BITS(12u);
        SHELF_MUL24_BITS(14u);
        SHELF_MUL24_BITS(16u);
        default: return hipErrorInvalidValue;
    }
#undef SHELF_MUL24_BITS
    return hipGetLastError();
}

template <uint32_t kNTiles>
hipError_t launch_groups(const Exl3GemmArgs& args, dim3 grid, hipStream_t stream) {
    // Fusing more than two groups spills registers and measured slower, so it runs as two.
    return args.groups >= 2u ? launch_bits<2u, kNTiles>(args, grid, stream)
                             : launch_bits<1u, kNTiles>(args, grid, stream);
}

}  // namespace

namespace {

constexpr uint32_t kActivateWarps = 8u;
constexpr uint32_t kActivateThreads = kActivateWarps * 32u;

__device__ __forceinline__ float exl3_swiglu_value(
    float g, float u, bool bf16_intermediate) {
    float a = g / (1.0f + (bf16_intermediate ? __expf(-g) : expf(-g)));
    if (bf16_intermediate) a = __bfloat162float(__float2bfloat16(a));
    return __bfloat162float(__float2bfloat16(u * a));
}

// One warp per grouped row: rotate + INT8 quantize the token row with the expert's suh.
// kSwiglu reads gate/up and applies SwiGLU in place of the BF16 input row.
template <bool kSwiglu>
__global__ void __launch_bounds__(kActivateThreads) exl3_grouped_activate_kernel(
    const shelf::bf16_t* __restrict__ input,
    const shelf::bf16_t* __restrict__ gate,
    const shelf::bf16_t* __restrict__ up,
    uint32_t gate_row_stride,
    uint32_t up_row_stride,
    uint32_t bf16_intermediate,
    const uint16_t* __restrict__ suh,
    uint8_t* __restrict__ codes,
    float* __restrict__ scales,
    const uint32_t* __restrict__ group_expert,
    const uint32_t* __restrict__ group_rows,
    const uint32_t* __restrict__ group_count,
    const uint32_t* __restrict__ group_row_base,
    const int32_t* __restrict__ row_token,
    uint32_t row_capacity,
    uint32_t k,
    uint32_t input_row_stride,
    uint64_t suh_batch_stride) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * kActivateWarps + warp;
    if (row >= row_capacity) return;
    const uint32_t group = row / kRowTile;
    if (group >= group_count[0]) return;
    const uint32_t local = row % kRowTile;
    if (local >= group_rows[group]) return;
    const uint32_t base = group_row_base != nullptr ? group_row_base[group] : group;
    const uint32_t out_row = base * kRowTile + local;
    int32_t token = static_cast<int32_t>(out_row);
    if (row_token != nullptr) token = row_token[out_row];
    if (token < 0) return;
    const uint32_t expert = group_expert[group];
    const uint16_t* suh_e = suh + static_cast<size_t>(expert) * suh_batch_stride / sizeof(uint16_t);
    const shelf::bf16_t* src = input + static_cast<uint64_t>(token) * input_row_stride;
    const shelf::bf16_t* gate_row = gate + static_cast<uint64_t>(token) * gate_row_stride;
    const shelf::bf16_t* up_row = up + static_cast<uint64_t>(token) * up_row_stride;
    const uint32_t chunks = k / 128u;
    for (uint32_t c = 0u; c < chunks; ++c) {
        const uint32_t k_base = c * 128u;
        const uint32_t off = k_base + lane * 4u;
        const float s0 = __half2float(__ushort_as_half(suh_e[k_base + lane * 4u + 0u]));
        const float s1 = __half2float(__ushort_as_half(suh_e[k_base + lane * 4u + 1u]));
        const float s2 = __half2float(__ushort_as_half(suh_e[k_base + lane * 4u + 2u]));
        const float s3 = __half2float(__ushort_as_half(suh_e[k_base + lane * 4u + 3u]));
        float v0, v1, v2, v3;
        if constexpr (kSwiglu) {
            v0 = exl3_swiglu_value(bf16_value(gate_row + off + 0u), bf16_value(up_row + off + 0u), bf16_intermediate != 0u) * s0;
            v1 = exl3_swiglu_value(bf16_value(gate_row + off + 1u), bf16_value(up_row + off + 1u), bf16_intermediate != 0u) * s1;
            v2 = exl3_swiglu_value(bf16_value(gate_row + off + 2u), bf16_value(up_row + off + 2u), bf16_intermediate != 0u) * s2;
            v3 = exl3_swiglu_value(bf16_value(gate_row + off + 3u), bf16_value(up_row + off + 3u), bf16_intermediate != 0u) * s3;
        } else {
            v0 = bf16_value(src + off + 0u) * s0;
            v1 = bf16_value(src + off + 1u) * s1;
            v2 = bf16_value(src + off + 2u) * s2;
            v3 = bf16_value(src + off + 3u) * s3;
        }
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
        peak = fmaxf(peak, __shfl_xor(peak, 8, 32));
        peak = fmaxf(peak, __shfl_xor(peak, 4, 32));
        peak = fmaxf(peak, __shfl_xor(peak, 2, 32));
        peak = fmaxf(peak, __shfl_xor(peak, 1, 32));
        const float scale = peak / 127.0f;
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        auto quant = [&](float v) -> uint32_t {
            const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
            return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
        };
        const uint32_t packed = quant(v0) | (quant(v1) << 8) | (quant(v2) << 16) |
                                (quant(v3) << 24);
        *reinterpret_cast<uint32_t*>(codes + static_cast<size_t>(out_row) * k + off) = packed;
        if (lane == 0u) scales[static_cast<size_t>(out_row) * chunks + c] = scale;
    }
}

}  // namespace

hipError_t launch_exl3_grouped_activate(
    const void* input,
    const void* suh,
    void* codes,
    float* scales,
    const uint32_t* group_expert,
    const uint32_t* group_rows,
    const uint32_t* group_count,
    const uint32_t* group_row_base,
    const int32_t* row_token,
    uint32_t row_capacity,
    uint32_t k,
    uint32_t input_row_stride,
    uint64_t suh_batch_stride,
    hipStream_t stream) {
    if (input == nullptr || suh == nullptr || codes == nullptr || scales == nullptr ||
        group_expert == nullptr || group_rows == nullptr || group_count == nullptr)
        return hipErrorInvalidValue;
    if (row_capacity == 0u || k == 0u || (k % 128u) != 0u) return hipErrorInvalidValue;
    const dim3 grid((row_capacity + kActivateWarps - 1u) / kActivateWarps);
    exl3_grouped_activate_kernel<false><<<grid, kActivateThreads, 0, stream>>>(
        static_cast<const shelf::bf16_t*>(input), nullptr, nullptr, 0u, 0u, 0u,
        static_cast<const uint16_t*>(suh), static_cast<uint8_t*>(codes), scales,
        group_expert, group_rows, group_count, group_row_base, row_token, row_capacity, k,
        input_row_stride, suh_batch_stride);
    return hipGetLastError();
}

hipError_t launch_exl3_grouped_swiglu_activate(
    const void* gate,
    const void* up,
    const void* suh,
    void* codes,
    float* scales,
    const uint32_t* group_expert,
    const uint32_t* group_rows,
    const uint32_t* group_count,
    const uint32_t* group_row_base,
    const int32_t* row_token,
    uint32_t row_capacity,
    uint32_t k,
    uint32_t gate_row_stride,
    uint32_t up_row_stride,
    uint32_t bf16_intermediate,
    uint64_t suh_batch_stride,
    hipStream_t stream) {
    if (gate == nullptr || up == nullptr || suh == nullptr || codes == nullptr ||
        scales == nullptr || group_expert == nullptr || group_rows == nullptr ||
        group_count == nullptr)
        return hipErrorInvalidValue;
    if (row_capacity == 0u || k == 0u || (k % 128u) != 0u) return hipErrorInvalidValue;
    const dim3 grid((row_capacity + kActivateWarps - 1u) / kActivateWarps);
    exl3_grouped_activate_kernel<true><<<grid, kActivateThreads, 0, stream>>>(
        nullptr, static_cast<const shelf::bf16_t*>(gate), static_cast<const shelf::bf16_t*>(up),
        gate_row_stride, up_row_stride, bf16_intermediate,
        static_cast<const uint16_t*>(suh), static_cast<uint8_t*>(codes), scales,
        group_expert, group_rows, group_count, group_row_base, row_token, row_capacity, k,
        0u, suh_batch_stride);
    return hipGetLastError();
}

hipError_t launch_exl3_mul24_grouped(const Exl3GemmArgs& args, uint32_t n_tiles, uint32_t grid_x,
                                     uint32_t grid_z, hipStream_t stream) {
    if (args.group_expert == nullptr || (n_tiles != 1u && n_tiles != 2u)) return hipErrorInvalidValue;
    if (args.expert_rates) {
        if (args.ka || args.half || args.trellis_batch_stride) return hipErrorInvalidValue;
    } else if (args.ka > 8u || args.half > 1u ||
               !quantization::exl3::exl3_valid_rate_x2(2u * args.ka + args.half)) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(grid_x, 1u, grid_z);
    return n_tiles == 2u ? launch_groups<2u>(args, grid, stream) : launch_groups<1u>(args, grid, stream);
}

namespace {

constexpr uint32_t kGateUpThreads = 512u;

template <uint32_t kNTiles, uint32_t RateX2, bool kPairK>
__device__ __forceinline__ void gemm_mul24_grouped_gate_up_swiglu_body(
    Exl3GemmArgs gate,
    Exl3GemmArgs up,
    void* act_output,
    uint32_t act_row_stride,
    uint32_t bf16_intermediate) {
    constexpr uint32_t kOutBlock = kOutBlockBase * kNTiles;
    constexpr uint32_t kNTilesPerBlock = kOutBlock / 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t half = warp >> 3u;
    const uint32_t w = warp & 7u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t n0 = blockIdx.x * kOutBlock;
    const uint32_t group_index = blockIdx.z;

    uint32_t r0 = 0u;
    uint32_t active_rows = 0u;
    uint32_t group_base = 0u;
    if (!exl3_detail::resolve_group_plan<1u>(gate, group_index, r0, active_rows, group_base))
        return;
    uint32_t u_r0 = 0u;
    uint32_t up_rows = 0u;
    uint32_t up_base = 0u;
    if (!exl3_detail::resolve_group_plan<1u>(up, group_index, u_r0, up_rows, up_base))
        return;
    if (active_rows != up_rows || group_base != up_base) return;

    constexpr uint32_t kXqPitch = kPairK ? kXqPitch2 : kXqPitch1;
    constexpr uint32_t kStageChunks = kPairK ? 2u : 1u;
    union StageSmem {
        uint8_t xbuf[2][kRowTile * kXqPitch];
        shelf::bf16_t out_bf16[2][kRowTile * kOutBlockBase];
    };
    __shared__ __align__(16) StageSmem stage;
    __shared__ __align__(16) float xs[2][kRowTile * kStageChunks];
    __shared__ __align__(16) float accum[2][kRowTile * kOutBlockBase];

    f32x8_t acc[kNTiles];
#pragma unroll
    for (uint32_t t = 0u; t < kNTiles; ++t)
        acc[t] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    Exl3GemmArgs args = (half == 0u) ? gate : up;
    const uint16_t* suh = static_cast<const uint16_t*>(args.suh);
    const uint16_t* svh = static_cast<const uint16_t*>(args.svh);
    const shelf::bf16_t* input = static_cast<const shelf::bf16_t*>(args.input);
    const uint32_t n_tiles_total = args.out_features / 16u;
    const uint32_t* trellis = static_cast<const uint32_t*>(args.trellis);
    const uint32_t k_chunks = args.k / 128u;
    const uint32_t n_tile = blockIdx.x * kNTilesPerBlock + w * kNTiles;

    auto run_chunks = [&]<uint32_t kNc>(uint32_t first_kc) {
        __syncthreads();
#pragma unroll
        for (uint32_t c = 0u; c < kNc; ++c) {
            const uint32_t k_base = (first_kc + c) * 128u;
            float suh_v[4];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i)
                suh_v[i] = __half2float(__ushort_as_half(suh[k_base + lane * 4u + i]));
            for (uint32_t r = w; r < kRowTile; r += 8u) {
                int32_t token = static_cast<int32_t>(r);
                if (args.row_token != nullptr && r < active_rows)
                    token = args.row_token[group_index * kRowTile + r];
                if (r >= active_rows || token < 0) {
                    if (lane == 0u) xs[half][c * kRowTile + r] = 0.f;
                    continue;
                }
                const uint32_t input_row =
                    args.row_token != nullptr ? static_cast<uint32_t>(token) : r;
                const shelf::bf16_t* src =
                    input + static_cast<uint64_t>(input_row) * args.input_row_stride +
                    k_base + lane * 4u;
                float v0 = bf16_value(src + 0) * suh_v[0];
                float v1 = bf16_value(src + 1) * suh_v[1];
                float v2 = bf16_value(src + 2) * suh_v[2];
                float v3 = bf16_value(src + 3) * suh_v[3];
                exl3_detail::fwht128(v0, v1, v2, v3, lane);
                v0 *= kInvSqrt128;
                v1 *= kInvSqrt128;
                v2 *= kInvSqrt128;
                v3 *= kInvSqrt128;
                float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
                peak = fmaxf(peak, __shfl_xor(peak, 8, 32));
                peak = fmaxf(peak, __shfl_xor(peak, 4, 32));
                peak = fmaxf(peak, __shfl_xor(peak, 2, 32));
                peak = fmaxf(peak, __shfl_xor(peak, 1, 32));
                const float scale = peak / 127.0f;
                const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
                auto quant = [&](float v) -> uint32_t {
                    const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
                    return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
                };
                const uint32_t packed = quant(v0) | (quant(v1) << 8) | (quant(v2) << 16) | (quant(v3) << 24);
                *reinterpret_cast<uint32_t*>(stage.xbuf[half] + r * kXqPitch + c * 128u + lane * 4u) = packed;
                if (lane == 0u) xs[half][c * kRowTile + r] = scale;
            }
        }
        __syncthreads();

        int32x8_t acci[kNTiles];
#pragma unroll
        for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acci[t][j] = 0;

#pragma unroll 2
        for (uint32_t ks = 0u; ks < 8u * kNc; ++ks) {
            uint32_t biased[kNTiles][8];
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                const uint32_t* tile =
                    trellis + (static_cast<uint64_t>(first_kc * 8u + ks) * n_tiles_total + n_tile + t) * (4u * RateX2);
                decode_biased<RateX2>(tile, lane, biased[t], RateX2);
            }
            const int32x2_t b = *reinterpret_cast<const int32x2_t*>(
                stage.xbuf[half] + lane16 * kXqPitch + ks * 16u + lane_high * 8u);
#pragma unroll
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                int32x2_t a;
                a[0] = static_cast<int32_t>((biased[t][0] | (biased[t][1] << 8) | (biased[t][2] << 16) |
                                             (biased[t][3] << 24)) ^ 0x80808080u);
                a[1] = static_cast<int32_t>((biased[t][4] | (biased[t][5] << 8) | (biased[t][6] << 16) |
                                             (biased[t][7] << 24)) ^ 0x80808080u);
                acci[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acci[t], false);
            }
            if ((ks & 7u) == 7u) {
                const uint32_t c = ks >> 3u;
                const float row_scale = xs[half][c * kRowTile + lane16];
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        acc[t][j] += static_cast<float>(acci[t][j]) * row_scale;
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acci[t][j] = 0;
            }
        }
    };

    if constexpr (kPairK) {
        uint32_t kc = 0u;
        for (; kc + 1u < k_chunks; kc += 2u) run_chunks.template operator()<2u>(kc);
        if (kc < k_chunks) run_chunks.template operator()<1u>(kc);
    } else {
        for (uint32_t kc = 0u; kc < k_chunks; ++kc) run_chunks.template operator()<1u>(kc);
    }

    const float scale = kInvSqrt128 * ::shelf::quantization::exl3::kExl3Int8GridStep;
#pragma unroll
    for (uint32_t cb = 0u; cb < kNTiles; ++cb) {
        if constexpr (kNTiles == 1u) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j)
                accum[half][lane16 * kOutBlockBase + w * 16u + lane_high * 8u + j] = acc[0][j];
        } else {
            if ((w >> 2u) == cb) {
                const uint32_t local_w = (w & 3u) * 2u;
#pragma unroll
                for (uint32_t t = 0u; t < kNTiles; ++t)
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        accum[half][lane16 * kOutBlockBase + (local_w + t) * 16u + lane_high * 8u + j] = acc[t][j];
            }
        }
        __syncthreads();
        for (uint32_t r = w; r < active_rows; r += 8u) {
            const float* src = accum[half] + r * kOutBlockBase + lane * 4u;
            float v0 = src[0];
            float v1 = src[1];
            float v2 = src[2];
            float v3 = src[3];
            exl3_detail::fwht128(v0, v1, v2, v3, lane);
            const uint32_t col = n0 + cb * kOutBlockBase + lane * 4u;
            const float y0 = v0 * scale * __half2float(__ushort_as_half(svh[col + 0u]));
            const float y1 = v1 * scale * __half2float(__ushort_as_half(svh[col + 1u]));
            const float y2 = v2 * scale * __half2float(__ushort_as_half(svh[col + 2u]));
            const float y3 = v3 * scale * __half2float(__ushort_as_half(svh[col + 3u]));
            shelf::bf16_t* smem = stage.out_bf16[half] + r * kOutBlockBase + lane * 4u;
            smem[0] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y0))};
            smem[1] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y1))};
            smem[2] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y2))};
            smem[3] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y3))};
        }
        __syncthreads();
        const uint32_t total = active_rows * kOutBlockBase;
        shelf::bf16_t* dst_base = static_cast<shelf::bf16_t*>(act_output) +
                                  static_cast<uint64_t>(group_base) * kRowTile * act_row_stride +
                                  n0 + cb * kOutBlockBase;
        for (uint32_t idx = tid; idx < total; idx += kGateUpThreads) {
            const uint32_t r = idx >> 7u;
            const uint32_t c = idx & 127u;
            const float g = bf16_value(stage.out_bf16[0] + idx);
            const float u = bf16_value(stage.out_bf16[1] + idx);
            const float y = exl3_swiglu_value(g, u, bf16_intermediate != 0u);
            dst_base[static_cast<uint64_t>(r) * act_row_stride + c] =
                shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y))};
        }
    }
}

template <uint32_t kNTiles, uint32_t RateX2, bool kPairK>
__global__ __launch_bounds__(kGateUpThreads)
void gemm_mul24_grouped_kernel_gate_up_swiglu(
    Exl3GemmArgs gate,
    Exl3GemmArgs up,
    void* act_output,
    uint32_t act_row_stride,
    uint32_t bf16_intermediate) {
    gemm_mul24_grouped_gate_up_swiglu_body<kNTiles, RateX2, kPairK>(
        gate, up, act_output, act_row_stride, bf16_intermediate);
}

template <uint32_t kNTiles, uint32_t RateX2>
hipError_t launch_gate_up_swiglu_one(
    const Exl3GemmArgs& gate,
    const Exl3GemmArgs& up,
    void* act_output,
    uint32_t act_row_stride,
    uint32_t bf16_intermediate,
    dim3 grid,
    bool pair_k,
    hipStream_t stream) {
    if (pair_k) {
        gemm_mul24_grouped_kernel_gate_up_swiglu<kNTiles, RateX2, true>
            <<<grid, kGateUpThreads, 0, stream>>>(
                gate, up, act_output, act_row_stride, bf16_intermediate);
    } else {
        gemm_mul24_grouped_kernel_gate_up_swiglu<kNTiles, RateX2, false>
            <<<grid, kGateUpThreads, 0, stream>>>(
                gate, up, act_output, act_row_stride, bf16_intermediate);
    }
    return hipGetLastError();
}

}

hipError_t launch_exl3_mul24_grouped_gate_up_swiglu(
    const Exl3GemmArgs& gate,
    const Exl3GemmArgs& up,
    void* act_output,
    uint32_t act_row_stride,
    uint32_t bf16_intermediate,
    uint32_t group_capacity,
    uint32_t n_tiles,
    hipStream_t stream) {
    if (gate.trellis == nullptr || gate.suh == nullptr || gate.svh == nullptr ||
        gate.input == nullptr || up.trellis == nullptr || up.suh == nullptr ||
        up.svh == nullptr || up.input == nullptr || act_output == nullptr ||
        gate.group_expert == nullptr || gate.group_rows == nullptr ||
        gate.group_count == nullptr || up.group_expert == nullptr ||
        up.group_rows == nullptr || up.group_count == nullptr) {
        return hipErrorInvalidValue;
    }
    if (gate.out_features == 0u || gate.out_features != up.out_features ||
        gate.k == 0u || gate.k != up.k || (gate.k % 128u) != 0u ||
        gate.input_row_stride < gate.k || up.input_row_stride < up.k ||
        act_row_stride < gate.out_features || group_capacity == 0u ||
        group_capacity > 65535u || (n_tiles != 1u && n_tiles != 2u) ||
        (gate.out_features % (kOutBlockBase * n_tiles)) != 0u) {
        return hipErrorInvalidValue;
    }
    if (gate.nmajor || up.nmajor || gate.expert_rates != nullptr || up.expert_rates != nullptr ||
        gate.ka != up.ka || gate.half != up.half) {
        return hipErrorNotSupported;
    }
    const uint32_t rate_x2 = 2u * gate.ka + gate.half;
    if (rate_x2 != 6u && rate_x2 != 8u) return hipErrorNotSupported;
    const dim3 grid(gate.out_features / (kOutBlockBase * n_tiles), 1u, group_capacity);
    const bool pair_k = (gate.k / 128u) >= 8u;
    if (n_tiles == 2u) {
        return rate_x2 == 8u
            ? launch_gate_up_swiglu_one<2u, 8u>(gate, up, act_output, act_row_stride, bf16_intermediate, grid, pair_k, stream)
            : launch_gate_up_swiglu_one<2u, 6u>(gate, up, act_output, act_row_stride, bf16_intermediate, grid, pair_k, stream);
    }
    return rate_x2 == 8u
        ? launch_gate_up_swiglu_one<1u, 8u>(gate, up, act_output, act_row_stride, bf16_intermediate, grid, pair_k, stream)
        : launch_gate_up_swiglu_one<1u, 6u>(gate, up, act_output, act_row_stride, bf16_intermediate, grid, pair_k, stream);
}

}  // namespace shelf::kernel
