#include <shelf/kernels/fused/exl3/group_body.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_half.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/projection.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <type_traits>

namespace shelf::kernel {
namespace {
using namespace exl3_detail;
using namespace exl3_detail::mul24;

// MT >= 3 keeps 8 waves per SIMD resident: left to itself the compiler takes ~236 VGPRs for MT=4 (6 waves) and the
// decode / WMMA chains are then too exposed. 9+ waves spill.
// kHighOcc selects that cap. Measured per bit width (MT=4, 64 rows, gate/up shape): 4 bit 231 -> 185 us, but 3 bit
// 180 -> 210, 5 bit 202 -> 276, 6 bit 207 -> 276 (the wider windows need more live registers and spill), so only the
// 4 bit kernels use it. The 4 bit gain holds from n = 5120 up to the 248320-row lm_head.
template <int BITS, int MT, bool kHighOcc, bool kPipe, bool Half = false>
__global__ void __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(kHighOcc && MT == 4 && kPipe ? 7 : (MT >= 3 && kHighOcc ? 8 : 1)))) exl3_mul24_gemm_kernel(
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const uint32_t code_row_stride,
    const uint32_t scale_row_stride_floats,
    const uint32_t* __restrict__ trellis,
    float* __restrict__ yprime,
    const uint32_t rows_cap,
    const uint32_t* __restrict__ active_rows,
    const uint32_t n,
    const uint32_t k,
    const uint32_t groups_per_split,
    const uint32_t row_blocks, const ::shelf::quantization::exl3::RateBlock* rate_blocks) {
    // Row blocks of one n tile are adjacent in blockIdx.x, so they start together and the second one reads the weights from L2.
    const uint32_t rb = blockIdx.x % row_blocks;
    const uint32_t nb = blockIdx.x / row_blocks;
    // active_rows (device) lets a launch sized for an upper bound skip the row tiles that hold nothing.
    const uint32_t rows = active_rows != nullptr ? min(rows_cap, *active_rows) : rows_cap;
    if (rb * (16u * MT) >= rows) return;
    const uint32_t rate_x2 = BITS ? 2u * BITS + Half : rate_blocks[nb / 2u].rate_x2;
    const uint32_t kWords = 4u * rate_x2;
    const uint32_t kBits = 128u * rate_x2;
    constexpr bool kAlignedWindows = BITS && !Half && (BITS % 4) == 0;
    constexpr bool kNeedW2 = kAlignedWindows ? ((((BITS + 16u) % 32u) + 7u * BITS + 16u) > 64u)
                                             : (Half ? (BITS >= 4) : !(BITS == 3 && MT == 2));

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t nt = nb * 4u + wave;
    const uint32_t n0 = nt * 16u;
    const uint32_t m0 = rb * (16u * MT);
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4u;

    // The lane's decode window (constant over all tiles).
    const uint32_t base_bit = (lane * 4u * rate_x2 + rate_x2 / 2u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;

    const int8_t* arow[MT];
    uint32_t arow_ok[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const uint32_t m = m0 + mt * 16u + col;
        arow_ok[mt] = m < rows;
        arow[mt] = codes + static_cast<size_t>(arow_ok[mt] ? m : 0u) * code_row_stride + half * 8u;
    }

    float accf[MT][8];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int i = 0; i < 8; ++i) accf[mt][i] = 0.0f;

    // split-K: blockIdx.z owns the 128-K groups [g0, g1) and writes its own yprime slice (rotate_out adds them).
    const uint32_t g0 = blockIdx.z * groups_per_split;
    const uint32_t g1 = min(k >> 7u, g0 + groups_per_split);
    yprime += static_cast<size_t>(blockIdx.z) * rows * n;
    // The resident trellis is n-major ([nt][kt] tiles, see exl3_tiles_to_nmajor): one wave walks one contiguous stream.
    if constexpr (BITS == 0) trellis += rate_blocks[nb / 2u].word_offset;
    constexpr bool kFast5 = !Half && BITS == 5;
    constexpr bool kFast6 = !Half && BITS == 6;
    const uint32_t local_nt = BITS ? nt : nt % 8u;
    const uint32_t* tile_base = trellis + static_cast<size_t>(local_nt) * (k >> 4u) * kWords;
    const size_t kt_stride = kWords;
    if constexpr (kFast5 || kFast6) {
        constexpr uint32_t kGroupWords = kFast5 ? 320u : 384u;
        constexpr uint32_t kLaneWords = kFast5 ? 10u : 12u;
        const uint32_t* wp_fast = tile_base + static_cast<size_t>(g0) * kGroupWords + lane;
        uint32_t cur_f[kLaneWords];
        uint32_t nxt_f[kPipe ? kLaneWords : 1u]{};
        if constexpr (kPipe) {
            #pragma unroll
            for (uint32_t w_i = 0u; w_i < kLaneWords; ++w_i) cur_f[w_i] = wp_fast[w_i * 32u];
        }
        for (uint32_t g = g0; g < g1; ++g) {
            if constexpr (!kPipe) {
                #pragma unroll
                for (uint32_t w_i = 0u; w_i < kLaneWords; ++w_i) cur_f[w_i] = wp_fast[w_i * 32u];
            }
            if constexpr (kPipe) {
                if (g + 1u < g1) {
                    #pragma unroll
                    for (uint32_t w_i = 0u; w_i < kLaneWords; ++w_i) nxt_f[w_i] = wp_fast[kGroupWords + w_i * 32u];
                }
            }
            int32x2_t afrag[MT][8];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (uint32_t s = 0u; s < 8u; ++s) {
                    afrag[mt][s] = *reinterpret_cast<const int32x2_t*>(arow[mt] + g * kBlock + s * 16u);
                    if (!arow_ok[mt]) { afrag[mt][s][0] = 0; afrag[mt][s][1] = 0; }
                }
            int32x8_t acc[MT];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][i] = 0;
            auto mma_tile = [&](uint32_t s, const int32x2_t b) {
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[mt][s], true, b, acc[mt], false);
                }
            };
            if constexpr (kFast5) {
                mma_tile(0u, fast_decode_tile_rate10<0u, true>(cur_f[0], cur_f[1], lane));
                mma_tile(1u, fast_decode_tile_rate10<1u, true>(cur_f[1], cur_f[2], lane));
                mma_tile(2u, fast_decode_tile_rate10<2u, true>(cur_f[2], cur_f[3], lane));
                mma_tile(3u, fast_decode_tile_rate10<3u, true>(cur_f[3], cur_f[4], lane));
                mma_tile(4u, fast_decode_tile_rate10<0u, true>(cur_f[5], cur_f[6], lane));
                mma_tile(5u, fast_decode_tile_rate10<1u, true>(cur_f[6], cur_f[7], lane));
                mma_tile(6u, fast_decode_tile_rate10<2u, true>(cur_f[7], cur_f[8], lane));
                mma_tile(7u, fast_decode_tile_rate10<3u, true>(cur_f[8], cur_f[9], lane));
            } else {
                mma_tile(0u, fast_decode_tile_rate12<false, true>(cur_f[0], cur_f[1], lane));
                mma_tile(1u, fast_decode_tile_rate12<true, true>(cur_f[1], cur_f[2], lane));
                mma_tile(2u, fast_decode_tile_rate12<false, true>(cur_f[3], cur_f[4], lane));
                mma_tile(3u, fast_decode_tile_rate12<true, true>(cur_f[4], cur_f[5], lane));
                mma_tile(4u, fast_decode_tile_rate12<false, true>(cur_f[6], cur_f[7], lane));
                mma_tile(5u, fast_decode_tile_rate12<true, true>(cur_f[7], cur_f[8], lane));
                mma_tile(6u, fast_decode_tile_rate12<false, true>(cur_f[9], cur_f[10], lane));
                mma_tile(7u, fast_decode_tile_rate12<true, true>(cur_f[10], cur_f[11], lane));
            }
            if constexpr (kPipe) {
                #pragma unroll
                for (uint32_t w_i = 0u; w_i < kLaneWords; ++w_i) cur_f[w_i] = nxt_f[w_i];
            }
            wp_fast += kGroupWords;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t m = m0 + mt * 16u + half * 8u + i;
                    const float sa = m < rows ? scales[static_cast<size_t>(m) * scale_row_stride_floats + g] : 0.0f;
                    accf[mt][i] += static_cast<float>(acc[mt][i]) * sa;
                }
            }
        }
    } else {
    const uint32_t* wp0 = tile_base + static_cast<size_t>(g0 * 8u) * kt_stride + i0;
    const uint32_t* wp1 = tile_base + static_cast<size_t>(g0 * 8u) * kt_stride + i1;
    const uint32_t* wp2 = tile_base + static_cast<size_t>(g0 * 8u) * kt_stride + i2;
    uint32_t cur[8][3];
    uint32_t nxt[8][3];
    if constexpr (kPipe) {
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            cur[s][0] = wp0[s * kt_stride];
            cur[s][1] = wp1[s * kt_stride];
            cur[s][2] = kNeedW2 ? (BITS == 0 ? load_w2_dynamic(wp2, s * kt_stride, off, rate_x2) : wp2[s * kt_stride]) : 0u;
        }
    }
    for (uint32_t g = g0; g < g1; ++g) {
        if constexpr (!kPipe) {
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                cur[s][0] = wp0[s * kt_stride];
                cur[s][1] = wp1[s * kt_stride];
                cur[s][2] = kNeedW2 ? (BITS == 0 ? load_w2_dynamic(wp2, s * kt_stride, off, rate_x2) : wp2[s * kt_stride]) : 0u;
            }
        }
        if (kPipe && g + 1u < g1) {
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                nxt[s][0] = wp0[(8u + s) * kt_stride];
                nxt[s][1] = wp1[(8u + s) * kt_stride];
                nxt[s][2] = kNeedW2 ? (BITS == 0 ? load_w2_dynamic(wp2, (8u + s) * kt_stride, off, rate_x2) : wp2[(8u + s) * kt_stride]) : 0u;
            }
        }
        int32x2_t afrag[MT][8];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                afrag[mt][s] = *reinterpret_cast<const int32x2_t*>(arow[mt] + g * kBlock + s * 16u);
                if (!arow_ok[mt]) { afrag[mt][s][0] = 0; afrag[mt][s][1] = 0; }
            }
        int32x8_t acc[MT];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[mt][i] = 0;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t w0 = cur[s][0];
            const uint32_t w1 = cur[s][1];
            const uint32_t w2 = cur[s][2];
            uint32_t packed[2] = {0u, 0u};
            if constexpr (Half && (BITS == 2 || BITS == 3 || BITS == 4)) {
                uint32_t half_ua = 0u;
                uint32_t half_ub = 0u;
                prepare_half_windows<static_cast<uint32_t>(2 * BITS + 1)>(w0, w1, w2, off, lane, half_ua, half_ub);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    uint32_t state;
                    if constexpr (BITS == 2) state = trellis_state_half5(half_ua, half_ub, i);
                    else if constexpr (BITS == 3) state = trellis_state_half7(half_ua, half_ub, i);
                    else state = trellis_state_half9(half_ua, half_ub, i);
                    const uint32_t b3 = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false);
                    packed[i >> 2u] |= (b3 >> 2u) << ((i & 3u) * 8u);
                }
            } else if constexpr (BITS == 0) {
                const uint64_t dyn_u01 = prepare_dynamic_u01(w0, w1, w2, off);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t state = trellis_state_dynamic64(dyn_u01, w2, off, rate_x2, i);
                    const uint32_t b3 = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false);
                    packed[i >> 2u] |= (b3 >> 2u) << ((i & 3u) * 8u);
                }
            } else {
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    uint32_t state;
                    if constexpr (!Half && BITS == 3 && (MT == 1 || MT == 2)) {
                        state = trellis_state_3bit(w0, w1, off, i);
                    } else if constexpr (kAlignedWindows) {
                        constexpr uint32_t off_c = (BITS + 32u - 16u) % 32u;
                        const uint32_t pos = off_c + i * BITS;
                        const uint32_t e = pos + 16u;
                        const uint32_t wl = (e - 1u) >> 5u;
                        const uint32_t r = 32u - (e - 32u * wl);
                        const uint32_t lo = wl == 0u ? w0 : (wl == 1u ? w1 : w2);
                        const uint32_t hi = wl == 0u ? 0u : (wl == 1u ? w0 : w1);
                        state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
                    } else {
                        const uint32_t pos = off + (i * rate_x2 + (rate_x2 & 1u)) / 2u;
                        const uint32_t e = pos + 16u;
                        const uint32_t wl = (e - 1u) >> 5u;
                        const uint32_t r = 32u - (e - 32u * wl);
                        const uint32_t lo = wl == 0u ? w0 : (wl == 1u ? w1 : w2);
                        const uint32_t hi = wl == 0u ? 0u : (wl == 1u ? w0 : w1);
                        state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
                    }
                    const uint32_t b3 = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false);
                    packed[i >> 2u] |= (b3 >> 2u) << ((i & 3u) * 8u);
                }
            }
            int32x2_t b;
            b[0] = static_cast<int32_t>(packed[0] ^ 0x80808080u);
            b[1] = static_cast<int32_t>(packed[1] ^ 0x80808080u);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[mt][s], true, b, acc[mt], false);
            }
        }

        #pragma unroll
        for (uint32_t s = 0u; kPipe && s < 8u; ++s) {
            cur[s][0] = nxt[s][0];
            cur[s][1] = nxt[s][1];
            cur[s][2] = nxt[s][2];
        }
        wp0 += 8u * kt_stride;
        wp1 += 8u * kt_stride;
        wp2 += 8u * kt_stride;

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t m = m0 + mt * 16u + half * 8u + i;
                const float sa = m < rows ? scales[static_cast<size_t>(m) * scale_row_stride_floats + g] : 0.0f;
                accf[mt][i] += static_cast<float>(acc[mt][i]) * sa;
            }
        }
    }
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t m = m0 + mt * 16u + half * 8u + i;
            if (m < rows)
                yprime[static_cast<size_t>(m) * n + n0 + col] = accf[mt][i] * ::shelf::quantization::exl3::kExl3Int8GridStep;
        }
    }
}

__global__ void zero_empty_gemm_splits(float* yprime, uint32_t rows_cap, const uint32_t* active_rows,
                                       uint32_t n, uint32_t first_empty) {
    const uint32_t rows = active_rows ? min(rows_cap, *active_rows) : rows_cap;
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const size_t split = first_empty + blockIdx.y;
    float* dst = yprime + (split * rows + row) * n;
    for (size_t col = threadIdx.x; col < n; col += blockDim.x) dst[col] = 0.0f;
}

template <int BITS, bool Half = false>
hipError_t launch_gemm_bits(
    const int8_t* codes, const float* scales, uint32_t code_stride, uint32_t sstride,
    const uint32_t* trellis, float* yprime, uint32_t rows, const uint32_t* active_rows, uint32_t n, uint32_t k, uint32_t splits, hipStream_t stream, const ::shelf::quantization::exl3::RateBlock* rate_blocks = nullptr) {
    const dim3 block(128);
    // Every row-tile width splits K: the grid is only n / 64 x row blocks, which leaves most of the device idle for
    // the projection shapes of a 27B model. Wider launches (> 64 rows, the prefill fallback) pass splits == 1.
    const uint32_t groups = k / kBlock;
    const uint32_t gps = (groups + splits - 1u) / splits;
    uint32_t sp = splits;
    if ((splits - 1u) * gps >= groups) {
        sp = (groups + gps - 1u) / gps;
        zero_empty_gemm_splits<<<dim3(rows, splits - sp), 256, 0, stream>>>(
            yprime, rows, active_rows, n, sp);
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess) return status;
    }
    // One K-split slice per blockIdx.z. The row-tile width follows the row count so a launch decodes the trellis once:
    // 16 rows per WMMA tile, MT tiles per wave.
    constexpr bool high_occ = !Half && BITS == 4;
    auto go = [&](auto mt_tag, auto pipe_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        constexpr bool pipe = decltype(pipe_tag)::value;
        const uint32_t rb = (rows + 16u * MT - 1u) / (16u * MT);
        const dim3 grid((n / 64u) * rb, 1, sp);
        exl3_mul24_gemm_kernel<BITS, MT, high_occ, pipe, Half><<<grid, block, 0, stream>>>(
            codes, scales, code_stride, sstride, trellis, yprime, rows, active_rows, n, k, gps, rb, rate_blocks);
    };
    using std::integral_constant;
    if constexpr (BITS == 5) {
        if (rows > 16u && rows <= 64u && k >= 1024u && active_rows == nullptr &&
            ((n == 512u && k <= 17408u) ||
             (n == 1024u && (k <= 8192u || (rows > 32u && k <= 17408u))))) {
            go(integral_constant<int, 4>{}, std::false_type{});
            return hipGetLastError();
        }
    }
    if constexpr (!Half && BITS == 4) {
        if (rows > 48u && rows <= 64u && k >= 1024u && active_rows == nullptr &&
            ((n == 512u && k <= 17408u) ||
             (n == 1024u && (k <= 5120u || (rows >= 56u && k <= 8192u))))) {
            go(integral_constant<int, 2>{}, std::true_type{});
            return hipGetLastError();
        }
    }
    if (rows <= 16u) go(integral_constant<int, 1>{}, std::bool_constant<BITS != 0>{});
    else if (rows <= 32u) go(integral_constant<int, 2>{}, std::true_type{});
    else if (rows <= 48u) go(integral_constant<int, 3>{}, std::true_type{});
    else go(integral_constant<int, 4>{}, std::true_type{});
    return hipGetLastError();
}

template <int BITS, uint32_t ROW_CHUNK>
__global__ void __launch_bounds__(256) exl3_mul24_fused_linear_kernel(
    const uint16_t* input, uint32_t input_row_stride,
    const uint16_t* suh, const uint16_t* svh,
    const uint32_t* trellis, uint16_t* out, uint32_t out_row_stride,
    uint32_t rows, uint32_t k, uint32_t n) {
    extern __shared__ __align__(16) uint8_t shared[];
    const uint32_t groups = k / kBlock;
    int8_t* codes = reinterpret_cast<int8_t*>(shared);
    float* scales = reinterpret_cast<float*>(shared + size_t(ROW_CHUNK) * k);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t row0 = blockIdx.y * ROW_CHUNK;
    const uint32_t cr = min(rows - row0, ROW_CHUNK);
    for (uint32_t m = 0u; m < cr; ++m) {
        for (uint32_t g = wave; g < groups; g += 8u) {
            const uint32_t col = g * kBlock + lane * 4u;
            const uint2 raw = *reinterpret_cast<const uint2*>(input + size_t(row0 + m) * input_row_stride + col);
            const uint2 hs = *reinterpret_cast<const uint2*>(suh + col);
            float v0 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xffffu)) * f16_bits_to_f32(static_cast<uint16_t>(hs.x & 0xffffu));
            float v1 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16u)) * f16_bits_to_f32(static_cast<uint16_t>(hs.x >> 16u));
            float v2 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xffffu)) * f16_bits_to_f32(static_cast<uint16_t>(hs.y & 0xffffu));
            float v3 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16u)) * f16_bits_to_f32(static_cast<uint16_t>(hs.y >> 16u));
            fwht128(v0, v1, v2, v3, lane);
            float peak = 0.0f;
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            peak = fmaxf(peak, fabsf(v0));
            peak = fmaxf(peak, fabsf(v1));
            peak = fmaxf(peak, fabsf(v2));
            peak = fmaxf(peak, fabsf(v3));
            for (uint32_t off = 16u; off != 0u; off >>= 1u)
                peak = fmaxf(peak, __shfl_xor(peak, off, 32u));
            const float scale = peak / 127.0f;
            uint32_t packed = 0u;
            if (scale > 0.0f) {
                const float q0 = fminf(fmaxf(rintf(v0 / scale), -128.0f), 127.0f);
                const float q1 = fminf(fmaxf(rintf(v1 / scale), -128.0f), 127.0f);
                const float q2 = fminf(fmaxf(rintf(v2 / scale), -128.0f), 127.0f);
                const float q3 = fminf(fmaxf(rintf(v3 / scale), -128.0f), 127.0f);
                packed = (static_cast<uint32_t>(static_cast<int8_t>(q0)) & 0xffu) |
                         ((static_cast<uint32_t>(static_cast<int8_t>(q1)) & 0xffu) << 8u) |
                         ((static_cast<uint32_t>(static_cast<int8_t>(q2)) & 0xffu) << 16u) |
                         ((static_cast<uint32_t>(static_cast<int8_t>(q3)) & 0xffu) << 24u);
            }
            *reinterpret_cast<uint32_t*>(codes + size_t(m) * k + col) = packed;
            if (lane == 0u) scales[size_t(m) * groups + g] = scale;
        }
    }
    __syncthreads();
    PlamoExl3Projection ep{};
    ep.svh = svh;
    ep.out = reinterpret_cast<::shelf::bf16_t*>(out) + size_t(row0) * out_row_stride;
    ep.out_stride = out_row_stride;
    group_body<BITS, 1, false, 8u, true, false, BITS == 4>(
        codes, scales, k, groups, trellis, nullptr, cr, nullptr, n, k, groups, 1u, blockIdx.x, 0u, &ep);
}

template <int BITS>
hipError_t launch_fused_bits(
    const uint16_t* input, uint32_t input_row_stride,
    const uint16_t* suh, const uint16_t* svh,
    const uint16_t* trellis, uint16_t* out, uint32_t out_row_stride,
    uint32_t rows, uint32_t n, uint32_t k, hipStream_t stream) {
    const uint32_t groups = k / kBlock;
    const uint64_t per_row = static_cast<uint64_t>(k) + static_cast<uint64_t>(groups) * sizeof(float);
    const uint64_t budget = 56ull * 1024ull;
    uint32_t row_chunk = 16u;
    while (row_chunk > rows) row_chunk >>= 1u;
    while (row_chunk > 1u && static_cast<uint64_t>(row_chunk) * per_row > budget)
        row_chunk >>= 1u;
    if (static_cast<uint64_t>(row_chunk) * per_row > budget)
        return hipErrorInvalidValue;
    const size_t shared = static_cast<size_t>(row_chunk) * per_row;
    const dim3 grid(n / 128u, (rows + row_chunk - 1u) / row_chunk);
    auto go = [&](auto rc) {
        constexpr uint32_t RC = decltype(rc)::value;
        exl3_mul24_fused_linear_kernel<BITS, RC><<<grid, 256, shared, stream>>>(
            input, input_row_stride, suh, svh, reinterpret_cast<const uint32_t*>(trellis), out,
            out_row_stride, rows, k, n);
    };
    using std::integral_constant;
    switch (row_chunk) {
        case 16u: go(integral_constant<uint32_t, 16u>{}); break;
        case 8u: go(integral_constant<uint32_t, 8u>{}); break;
        case 4u: go(integral_constant<uint32_t, 4u>{}); break;
        case 2u: go(integral_constant<uint32_t, 2u>{}); break;
        default: go(integral_constant<uint32_t, 1u>{}); break;
    }
    return hipGetLastError();
}

template <bool BF16>
__global__ void __launch_bounds__(kBlock) exl3_mul24_rotate_out_kernel(
    const float* __restrict__ yprime,
    const uint16_t* __restrict__ svh,
    void* __restrict__ out,
    const uint32_t n,
    const uint32_t out_row_stride,
    const uint32_t splits) {
    __shared__ float smem[kBlock];
    const uint32_t t = threadIdx.x;
    const uint32_t m = blockIdx.x;
    const uint32_t col = blockIdx.y * kBlock + t;
    float v = 0.0f;
    for (uint32_t z = 0u; z < splits; ++z)
        v += yprime[(static_cast<size_t>(z) * gridDim.x + m) * n + col];
    v = fwht128_smem(v, smem, t) * kInvSqrt128 * f16_bits_to_f32(svh[col]);
    if constexpr (BF16) {
        reinterpret_cast<::shelf::bf16_t*>(out)[static_cast<size_t>(m) * out_row_stride + col] =
            ::shelf::bf16_t{f32_to_bf16_rne_device(v)};
    } else {
        reinterpret_cast<float*>(out)[static_cast<size_t>(m) * out_row_stride + col] = v;
    }
}

template <bool BF16, bool TILED>
__global__ void __launch_bounds__(256) exl3_mul24_rotate_out_f4_kernel(
    const float* __restrict__ yprime,
    const uint16_t* __restrict__ svh,
    void* __restrict__ out,
    const uint32_t n,
    const uint32_t out_row_stride,
    const uint32_t splits,
    const uint32_t rows) {
    const uint32_t m = TILED ? blockIdx.x : blockIdx.x * 8u + (threadIdx.x >> 5u);
    if (m >= rows) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t first = TILED ? blockIdx.y * 8u + (threadIdx.x >> 5u) : 0u;
    const uint32_t limit = TILED ? min(n / kBlock, (blockIdx.y + 1u) * 8u) : n / kBlock;
    for (uint32_t cb = first; cb < limit; cb += TILED ? 8u : 1u) {
        const uint32_t col = cb * kBlock + lane * 4u;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        for (uint32_t z = 0u; z < splits; ++z) {
            const float4 y = *reinterpret_cast<const float4*>(
                yprime + (static_cast<size_t>(z) * rows + m) * n + col);
            v0 += y.x;
            v1 += y.y;
            v2 += y.z;
            v3 += y.w;
        }
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        v0 = (v0 * kInvSqrt128) * f16_bits_to_f32(svh[col + 0u]);
        v1 = (v1 * kInvSqrt128) * f16_bits_to_f32(svh[col + 1u]);
        v2 = (v2 * kInvSqrt128) * f16_bits_to_f32(svh[col + 2u]);
        v3 = (v3 * kInvSqrt128) * f16_bits_to_f32(svh[col + 3u]);
        const size_t index = static_cast<size_t>(m) * out_row_stride + col;
        if constexpr (BF16) {
            uint2 packed;
            packed.x = static_cast<uint32_t>(f32_to_bf16_rne_device(v0)) |
                       (static_cast<uint32_t>(f32_to_bf16_rne_device(v1)) << 16u);
            packed.y = static_cast<uint32_t>(f32_to_bf16_rne_device(v2)) |
                       (static_cast<uint32_t>(f32_to_bf16_rne_device(v3)) << 16u);
            *reinterpret_cast<uint2*>(reinterpret_cast<::shelf::bf16_t*>(out) + index) = packed;
        } else {
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + index) = float4{v0, v1, v2, v3};
        }
    }
}


// per-128-K-group activation scales, so the activations get ONE scale per row (the max group scale) and the
// per-group codes are re-rounded onto it. A row whose group scales differ a lot (a massive-activation token) would lose
// most of its resolution that way, so such rows keep their group codes and are computed by the fused per-group
// kernel instead; the dense GEMM result for them is ignored.
//   rowstat: rowscale[m] = max_g s_g; flag[m] = (max^2 > share * sum_g s_g^2), i.e. one group holds more than `share`
//            of the row's scale energy (a massive-activation token).
//   rowslot: flagged rows get consecutive slots in row order (deterministic); beyond `cap` they stay unflagged.
//   rowfinish: flagged rows are copied (codes + scales) to the compact buffers; the others are re-rounded in place.
}  // namespace

hipError_t launch_exl3_mul24_fused_linear(
    const uint16_t* input, uint32_t input_row_stride,
    const uint16_t* suh, const uint16_t* svh,
    const uint16_t* trellis, void* out, uint32_t out_row_stride,
    uint32_t rows, uint32_t n, uint32_t k, uint32_t bits, hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (!input || !suh || !svh || !trellis || !out || rows > 32u || n == 0u ||
        (n % 128u) != 0u || k == 0u || (k % kBlock) != 0u ||
        out_row_stride < n || (reinterpret_cast<uintptr_t>(input) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(suh) & 7u) != 0u || (reinterpret_cast<uintptr_t>(svh) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(trellis) & 3u) != 0u || (reinterpret_cast<uintptr_t>(out) & 7u) != 0u ||
        input_row_stride < k || (input_row_stride % 4u) != 0u || (out_row_stride % 4u) != 0u ||
        (bits != 3u && bits != 4u && bits != 5u && bits != 6u))
        return hipErrorInvalidValue;
    uint16_t* out16 = static_cast<uint16_t*>(out);
    if (bits == 3u)
        return launch_fused_bits<3>(input, input_row_stride, suh, svh, trellis, out16, out_row_stride,
                                    rows, n, k, stream);
    if (bits == 5u)
        return launch_fused_bits<5>(input, input_row_stride, suh, svh, trellis, out16, out_row_stride,
                                    rows, n, k, stream);
    if (bits == 6u)
        return launch_fused_bits<6>(input, input_row_stride, suh, svh, trellis, out16, out_row_stride,
                                    rows, n, k, stream);
    return launch_fused_bits<4>(input, input_row_stride, suh, svh, trellis, out16, out_row_stride,
                                rows, n, k, stream);
}

hipError_t launch_exl3_mul24_gemm(
    const int8_t* codes, const float* scales, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, const uint16_t* trellis, uint32_t bits, float* yprime,
    uint32_t rows, uint32_t n, uint32_t k, uint32_t splits, hipStream_t stream, const uint32_t* active_rows, bool half, const ::shelf::quantization::exl3::RateBlock* rate_blocks) {
    if (rows == 0u) return hipSuccess;
    if (splits == 0u || splits > k / kBlock) return hipErrorInvalidValue;
    if ((n % 64u) != 0u || (k % kBlock) != 0u || (scale_row_stride_bytes % 4u) != 0u)
        return hipErrorInvalidValue;
    const uint32_t sstride = scale_row_stride_bytes / 4u;
    const uint32_t* t32 = reinterpret_cast<const uint32_t*>(trellis);
    if (rate_blocks && (bits || half || n % 128u)) return hipErrorInvalidValue;
    if (rate_blocks)
        return launch_gemm_bits<0>(codes, scales, code_row_stride_bytes, sstride, t32, yprime, rows,
                                   active_rows, n, k, splits, stream, rate_blocks);
    if (half) {
        switch (bits) {
            case 2: return launch_gemm_bits<2, true>(codes, scales, code_row_stride_bytes, sstride, t32, yprime, rows, active_rows, n, k, splits, stream);
            case 3: return launch_gemm_bits<3, true>(codes, scales, code_row_stride_bytes, sstride, t32, yprime, rows, active_rows, n, k, splits, stream);
            case 4: return launch_gemm_bits<4, true>(codes, scales, code_row_stride_bytes, sstride, t32, yprime, rows, active_rows, n, k, splits, stream);
            default: return hipErrorInvalidValue;
        }
    }
    switch (bits) {
        case 1: return launch_gemm_bits<1>(codes, scales, code_row_stride_bytes, sstride, t32, yprime, rows, active_rows, n, k, splits, stream);
        case 2: return launch_gemm_bits<2>(codes, scales, code_row_stride_bytes, sstride, t32, yprime, rows, active_rows, n, k, splits, stream);
        case 3: return launch_gemm_bits<3>(codes, scales, code_row_stride_bytes, sstride, t32, yprime, rows, active_rows, n, k, splits, stream);
        case 4: return launch_gemm_bits<4>(codes, scales, code_row_stride_bytes, sstride, t32, yprime, rows, active_rows, n, k, splits, stream);
        case 5: return launch_gemm_bits<5>(codes, scales, code_row_stride_bytes, sstride, t32, yprime, rows, active_rows, n, k, splits, stream);
        case 6: return launch_gemm_bits<6>(codes, scales, code_row_stride_bytes, sstride, t32, yprime, rows, active_rows, n, k, splits, stream);
        case 7: return launch_gemm_bits<7>(codes, scales, code_row_stride_bytes, sstride, t32, yprime, rows, active_rows, n, k, splits, stream);
        case 8: return launch_gemm_bits<8>(codes, scales, code_row_stride_bytes, sstride, t32, yprime, rows, active_rows, n, k, splits, stream);
        default: return hipErrorInvalidValue;
    }
}

template <bool kF4, bool kBF16, bool kTiled = false>
hipError_t launch_rotate_out_impl(const float* yprime, const uint16_t* svh, void* out, uint32_t rows, uint32_t n,
                                  uint32_t out_row_stride, uint32_t splits, hipStream_t stream) {
    if constexpr (kF4) {
        const dim3 grid(kTiled ? rows : (rows + 7u) / 8u, kTiled ? (n / kBlock + 7u) / 8u : 1u);
        exl3_mul24_rotate_out_f4_kernel<kBF16, kTiled>
            <<<grid, 256, 0, stream>>>(yprime, svh, out, n, out_row_stride, splits, rows);
    } else {
        const dim3 grid(rows, n / kBlock);
        exl3_mul24_rotate_out_kernel<kBF16>
            <<<grid, kBlock, 0, stream>>>(yprime, svh, out, n, out_row_stride, splits);
    }
    return hipGetLastError();
}

hipError_t launch_exl3_mul24_rotate_out(
    const float* yprime, const uint16_t* svh, void* out, Exl3OutputDType out_dtype, uint32_t rows,
    uint32_t n, uint32_t out_row_stride, uint32_t splits, hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (n == 0u || (n % kBlock) != 0u) return hipErrorInvalidValue;
    const bool aligned = rotate_f4_enabled() && (out_row_stride % 4u) == 0u;
    const bool bf16 = out_dtype == Exl3OutputDType::BF16;
    const bool tiled_rows = rows < 256u ||
        (rows < kRotateOutF4MinRows &&
         ((n == 5120u && rows > 256u) || n == 6144u || n == 10240u ||
          n == 12288u || n == 17408u || n >= 65536u));
    const uint64_t plane_bytes = static_cast<uint64_t>(rows) * n * sizeof(float);
    const bool tiled = aligned && tiled_rows &&
        plane_bytes != 4ull * 1024ull * 1024ull && plane_bytes != 5ull * 1024ull * 1024ull &&
        plane_bytes != 6ull * 1024ull * 1024ull &&
        !(bf16 && n == 5120u && rows == 255u && splits == 1u) &&
        (reinterpret_cast<uintptr_t>(yprime) % 16u) == 0u &&
        (reinterpret_cast<uintptr_t>(out) % (bf16 ? 8u : 16u)) == 0u &&
        ((rows >= 8u && n >= 5120u) || n >= 65536u);
    const bool f4 = aligned && rows >= kRotateOutF4MinRows;
    if (tiled)
        return bf16 ? launch_rotate_out_impl<true, true, true>(yprime, svh, out, rows, n, out_row_stride, splits, stream)
                    : launch_rotate_out_impl<true, false, true>(yprime, svh, out, rows, n, out_row_stride, splits, stream);
    if (f4)
        return bf16 ? launch_rotate_out_impl<true, true>(yprime, svh, out, rows, n, out_row_stride, splits, stream)
                    : launch_rotate_out_impl<true, false>(yprime, svh, out, rows, n, out_row_stride, splits, stream);
    return bf16 ? launch_rotate_out_impl<false, true>(yprime, svh, out, rows, n, out_row_stride, splits, stream)
                : launch_rotate_out_impl<false, false>(yprime, svh, out, rows, n, out_row_stride, splits, stream);
}



}  // namespace shelf::kernel
