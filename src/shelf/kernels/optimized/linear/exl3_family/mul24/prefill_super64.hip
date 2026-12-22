#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace shelf::kernel {
namespace {
using namespace ::shelf::kernel::exl3_detail;
using namespace ::shelf::kernel::exl3_detail::mul24;
using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using int32x8_t = int32_t __attribute__((ext_vector_type(8)));

// Prefill INT8 WMMA tile for the rowscale contract. The weights (B) live in a
// per (n tile, 64-K supertile) fragment plane, so a lane's 32 bytes are its four
// k16 fragments and a wave reads a contiguous KiB straight into registers,
// bypassing LDS. The activations (A) are staged in LDS one 64-K tile at a time
// and shared by the four waves that sweep N. One barrier a staged tile, the next
// tile's loads are issued unconditionally, and each weight half is refilled after
// its fragments are consumed.
//
// FUSE adds the rotate-out epilogue (rowscale, H128, svh, BF16 store) so the
// int32 accumulator never reaches memory. Rows with a flag slot keep the
// separate per-group result and are written by the flagged-only fixup.
constexpr uint32_t kSuperK = 64u;
constexpr uint32_t kBlockM = 128u;
constexpr uint32_t kBlockN = 256u;
constexpr uint32_t kTilesM = 4u;
constexpr uint32_t kTilesN = 4u;
constexpr uint32_t kWavesM = 2u;
constexpr uint32_t kWavesN = 4u;
constexpr uint32_t kWaves = kWavesM * kWavesN;
constexpr uint32_t kThreads = kWaves * 32u;
constexpr uint32_t kSteps = kSuperK / 16u;
constexpr uint32_t kStride = kSuperK + 8u;
constexpr uint32_t kASize = kBlockM * kStride;
constexpr uint32_t kChunks = kSuperK / 16u;
constexpr uint32_t kPassA = (kBlockM * kChunks + kThreads - 1u) / kThreads;
constexpr uint32_t kGroupM = 4u;
constexpr uint32_t kGroups = kBlockM / 16u;

template <bool FULL, bool FUSE>
__global__ void __launch_bounds__(kThreads) exl3_mul24_prefill_super64_kernel(
    const int8_t* __restrict__ a, const int8_t* __restrict__ wshuf,
    int32_t* __restrict__ c, uint32_t rows, uint32_t n, uint32_t n_base, uint32_t k,
    const float* __restrict__ rowscale, const int32_t* __restrict__ slots,
    const uint16_t* __restrict__ svh, void* __restrict__ out,
    uint32_t out_row_stride) {
    __shared__ union {
        int8_t smem[2u * kASize];
        int32_t scratch[16u * kBlockN];
    } lds;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t tid = threadIdx.x;
    const uint32_t row = lane & 15u;
    const uint32_t half = lane >> 4u;

    uint32_t bm = blockIdx.x, bn = blockIdx.y;
    if (gridDim.x > kGroupM) {
        const uint32_t per = kGroupM * gridDim.y;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t first = (lin / per) * kGroupM, r = lin % per;
        const uint32_t gm = min(gridDim.x - first, kGroupM);
        bm = first + r % gm;
        bn = r / gm;
    }
    const uint32_t m0 = bm * kBlockM;
    const uint32_t n0 = n_base + bn * kBlockN;
    const uint32_t wm = wave % kWavesM;
    const uint32_t wn = wave / kWavesM;
    const uint32_t ntile = n0 / 16u + wn * kTilesN;
    const uint32_t ksuper = k / kSuperK;

    int32x8_t acc[kTilesM][kTilesN];
    #pragma unroll
    for (uint32_t mt = 0; mt < kTilesM; ++mt)
        #pragma unroll
        for (uint32_t nt = 0; nt < kTilesN; ++nt)
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) acc[mt][nt][i] = 0;

    uint4 ar[kPassA];
    const uint32_t ar0 = tid / kChunks, ac0 = (tid % kChunks) * 16u;
    auto load_a = [&](uint32_t s) {
        const size_t k0 = static_cast<size_t>(s) * kSuperK;
        #pragma unroll
        for (uint32_t p = 0; p < kPassA; ++p) {
            const uint32_t m = m0 + ar0 + p * (kThreads / kChunks);
            const size_t offset = static_cast<size_t>(FULL ? m : min(m, rows - 1u)) * k;
            ar[p] = *reinterpret_cast<const uint4*>(a + offset + ac0 + k0);
        }
    };
    auto store_a = [&](uint32_t buf) {
        int8_t* da = lds.smem + buf * kASize;
        #pragma unroll
        for (uint32_t p = 0; p < kPassA; ++p) {
            const uint32_t r = ar0 + p * (kThreads / kChunks);
            uint2* d = reinterpret_cast<uint2*>(da + r * kStride + ac0);
            const uint2* v = reinterpret_cast<const uint2*>(&ar[p]);
            d[0] = v[0];
            d[1] = v[1];
        }
    };

    int32x2_t w[kTilesN][4];
    const size_t w_nt_stride = static_cast<size_t>(ksuper) * 1024u;
    const int8_t* const w_base = wshuf + static_cast<size_t>(ntile) * w_nt_stride + static_cast<size_t>(lane) * 32u;
    auto load_w_half = [&](uint32_t s, uint32_t h) {
        const size_t s_off = static_cast<size_t>(s) * 1024u + h * 16u;
        #pragma unroll
        for (uint32_t nt = 0; nt < kTilesN; ++nt) {
            const uint4 lo = *reinterpret_cast<const uint4*>(w_base + nt * w_nt_stride + s_off);
            w[nt][h * 2u + 0u][0] = static_cast<int32_t>(lo.x);
            w[nt][h * 2u + 0u][1] = static_cast<int32_t>(lo.y);
            w[nt][h * 2u + 1u][0] = static_cast<int32_t>(lo.z);
            w[nt][h * 2u + 1u][1] = static_cast<int32_t>(lo.w);
        }
    };

    load_a(0u);
    load_w_half(0u, 0u);
    load_w_half(0u, 1u);
    store_a(0u);
    detail::lds_barrier();

    for (uint32_t s = 0; s < ksuper; ++s) {
        const uint32_t sn = (s + 1u < ksuper) ? (s + 1u) : s;
        load_a(sn);

        const int8_t* pa = lds.smem + (s & 1u) * kASize;
        #pragma unroll
        for (uint32_t ks = 0; ks < kSteps; ++ks) {
            #pragma unroll
            for (uint32_t mt = 0; mt < kTilesM; ++mt) {
                const int32x2_t af = *reinterpret_cast<const int32x2_t*>(
                    pa + (wm * (kTilesM * 16u) + mt * 16u + row) * kStride + ks * 16u + half * 8u);
                #pragma unroll
                for (uint32_t nt = 0; nt < kTilesN; ++nt)
                    acc[mt][nt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, af, true, w[nt][ks], acc[mt][nt], false);
            }
            if (ks == 1u) load_w_half(sn, 0u);
            if (ks + 1u == kSteps) load_w_half(sn, 1u);
        }

        store_a((s + 1u) & 1u);
        detail::lds_barrier();
    }

    if constexpr (!FUSE) {
        #pragma unroll
        for (uint32_t mt = 0; mt < kTilesM; ++mt)
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t m = m0 + wm * (kTilesM * 16u) + mt * 16u + half * 8u + i;
                if (m >= rows) continue;
                #pragma unroll
                for (uint32_t nt = 0; nt < kTilesN; ++nt)
                    c[static_cast<size_t>(m) * n + (n0 + wn * (kTilesN * 16u) + nt * 16u) + row] =
                        acc[mt][nt][i];
            }
    } else {
        uint32_t* const ob = reinterpret_cast<uint32_t*>(out);
        const uint32_t orow = out_row_stride / 2u;
        #pragma unroll
        for (uint32_t g = 0; g < kGroups; ++g) {
            if (wm == g / kTilesM) {
                const uint32_t mt = g % kTilesM;
                #pragma unroll
                for (uint32_t nt = 0; nt < kTilesN; ++nt)
                    #pragma unroll
                    for (uint32_t i = 0; i < 8u; ++i)
                        lds.scratch[(half * 8u + i) * kBlockN + wn * (kTilesN * 16u) + nt * 16u + row] =
                            acc[mt][nt][i];
            }
            detail::lds_barrier();
            #pragma unroll
            for (uint32_t rr = 0; rr < 2u; ++rr) {
                const uint32_t rl = wave * 2u + rr;
                const uint32_t m = m0 + g * 16u + rl;
                if (m >= rows || slots[m] >= 0) continue;
                const float rs = rowscale[m];
                #pragma unroll
                for (uint32_t b = 0; b < 2u; ++b) {
                    const uint32_t col = b * 128u + lane * 4u;
                    const int4 a4 = *reinterpret_cast<const int4*>(&lds.scratch[rl * kBlockN + col]);
                    const uint2 packed = rotate_i32_block_bf16(a4, rs, svh, n0 + col, lane);
                    *reinterpret_cast<uint2*>(ob + static_cast<size_t>(m) * orow +
                                              ((n0 + col) >> 1u)) = packed;
                }
            }
            detail::lds_barrier();
        }
    }
}

// A launch whose grid runs for more than about a millisecond is followed by a ~260 us stall
// before the next kernel starts (measured by kernel trace), so the tile is cut into column
// bands that each finish well under that. A column band keeps the weight plane read per
// (row block, n tile) unchanged; row bands would re-read it per band. The duration is
// proportional to row blocks x n tiles x k.
constexpr float kMsPerCtaK = 3.0e-7f;
constexpr float kMaxLaunchMs = 0.84f;

inline uint32_t super64_launch_parts(uint32_t row_blocks, uint32_t n_blocks, uint32_t k) {
    const float ms = static_cast<float>(row_blocks) * static_cast<float>(n_blocks) *
                     static_cast<float>(k) * kMsPerCtaK;
    uint32_t parts = static_cast<uint32_t>(ms / kMaxLaunchMs) + 1u;
    if (parts > row_blocks) parts = row_blocks;
    return parts == 0u ? 1u : parts;
}

template <bool FUSE>
hipError_t launch_super64_tiles(
    const int8_t* codes, const int8_t* weights, int32_t* yprime, uint32_t rows,
    uint32_t n, uint32_t k, const float* rowscale, const int32_t* slots,
    const uint16_t* svh, void* out, uint32_t out_row_stride, hipStream_t stream) {
    const uint32_t n_blocks = n / kBlockN;
    const uint32_t full_blocks = rows / kBlockM;
    if (full_blocks != 0u) {
        const uint32_t parts = super64_launch_parts(full_blocks, n_blocks, k);
        const uint32_t nb_part = (n_blocks + parts - 1u) / parts;
        for (uint32_t b0 = 0u; b0 < n_blocks; b0 += nb_part) {
            const dim3 grid(full_blocks, min(n_blocks - b0, nb_part));
            exl3_mul24_prefill_super64_kernel<true, FUSE><<<grid, kThreads, 0, stream>>>(
                codes, weights, yprime, rows, n, b0 * kBlockN, k,
                rowscale, slots, svh, out, out_row_stride);
            const auto err = hipGetLastError();
            if (err != hipSuccess) return err;
        }
    }
    const uint32_t tail = rows % kBlockM;
    if (tail == 0u || n_blocks == 0u) return hipSuccess;
    const size_t base = rows - tail;
    if constexpr (FUSE) {
        rowscale += base;
        slots += base;
        out = static_cast<uint16_t*>(out) + base * out_row_stride;
    } else {
        yprime += base * n;
    }
    exl3_mul24_prefill_super64_kernel<false, FUSE><<<dim3(1u, n_blocks), kThreads, 0, stream>>>(
        codes + base * k, weights, yprime, tail, n, 0u, k,
        rowscale, slots, svh, out, out_row_stride);
    return hipGetLastError();
}
}  // namespace

hipError_t launch_exl3_mul24_prefill_super64(
    const int8_t* codes, const int8_t* weights_super64, int32_t* yprime,
    uint32_t rows, uint32_t n, uint32_t k, hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (!codes || !weights_super64 || !yprime) return hipErrorInvalidValue;
    if ((n % kBlockN) != 0u || (k % kSuperK) != 0u) return hipErrorInvalidValue;
    return launch_super64_tiles<false>(codes, weights_super64, yprime, rows, n, k,
                                       nullptr, nullptr, nullptr, nullptr, 0u, stream);
}

hipError_t launch_exl3_mul24_prefill_super64_fused(
    const int8_t* codes, const int8_t* weights_super64, const float* rowscale,
    const int32_t* slots, const uint16_t* svh, void* out, uint32_t out_row_stride,
    uint32_t rows, uint32_t n, uint32_t k, hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (!codes || !weights_super64 || !rowscale || !slots || !svh || !out)
        return hipErrorInvalidValue;
    if ((n % kBlockN) != 0u || (k % kSuperK) != 0u || (out_row_stride % 2u) != 0u)
        return hipErrorInvalidValue;
    return launch_super64_tiles<true>(codes, weights_super64, nullptr, rows, n, k,
                                      rowscale, slots, svh, out, out_row_stride, stream);
}

namespace prefill_gemmd_detail {

using i2v = int32_t __attribute__((ext_vector_type(2)));
using i8v = int32_t __attribute__((ext_vector_type(8)));
using f8v = float __attribute__((ext_vector_type(8)));
using f4v = float __attribute__((ext_vector_type(4)));

constexpr float kInvSqrt128G = 0.08838834764831845f;
constexpr float kGridStepG = ::shelf::quantization::exl3::kExl3Int8GridStep;

__device__ __forceinline__ uint32_t bf16_hi_rne_g(float f) {
    const uint32_t u = __float_as_uint(f);
    return u + 0x7fffu + ((u >> 16u) & 1u);
}

__device__ __forceinline__ uint32_t bf16x2_rne_g(float lo, float hi) {
    return __builtin_amdgcn_perm(bf16_hi_rne_g(hi), bf16_hi_rne_g(lo), 0x07060302u);
}

__device__ __forceinline__ float x16_g(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
        __builtin_bit_cast(int, v), __builtin_bit_cast(int, v),
        0x76543210, (int)0xFEDCBA98, false, false));
}

template <uint32_t RateX2 = 8u>
__device__ __forceinline__ void wdec_strip_g(
    const uint32_t* __restrict__ trellis, int8_t* __restrict__ dense,
    uint32_t rt, uint32_t dst_rt, uint32_t k, uint32_t wave, uint32_t lane,
    const ::shelf::quantization::exl3::RateBlock* blocks = nullptr) {
    const uint32_t rate = RateX2 ? RateX2 : blocks[rt / 8u].rate_x2;
    const uint32_t kWords = 4u * rate, kBits = 128u * rate;
    const uint32_t ksuper = k >> 6u;
    const uint32_t base_bit = (lane * 4u * rate + rate / 2u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    if constexpr (!RateX2) trellis += blocks[rt / 8u].word_offset;
    const uint32_t* const t_row = trellis + static_cast<size_t>(RateX2 ? rt : rt % 8u) * (k >> 4u) * kWords;
    int8_t* const d_row = dense + static_cast<size_t>(dst_rt) * ksuper * 1024u + static_cast<size_t>(lane) * 32u;
    for (uint32_t ks = wave; ks < ksuper; ks += 8u) {
        const uint32_t* const tile0 = t_row + static_cast<size_t>(ks * 4u) * kWords;
        int8_t* const dst = d_row + static_cast<size_t>(ks) * 1024u;
        if constexpr (RateX2 == 8u) {
            const uint32_t w0 = tile0[lane];
            const uint32_t w1 = tile0[32u + lane];
            const uint32_t w2 = tile0[64u + lane];
            const uint32_t w3 = tile0[96u + lane];
            const fast_i32x2_t a0 = fast_decode_tile_rate8<true>(w0, lane);
            const fast_i32x2_t a1 = fast_decode_tile_rate8<true>(w1, lane);
            const fast_i32x2_t a2 = fast_decode_tile_rate8<true>(w2, lane);
            const fast_i32x2_t a3 = fast_decode_tile_rate8<true>(w3, lane);
            *reinterpret_cast<uint2*>(dst + 0u) = make_uint2(static_cast<uint32_t>(a0[0]), static_cast<uint32_t>(a0[1]));
            *reinterpret_cast<uint2*>(dst + 8u) = make_uint2(static_cast<uint32_t>(a1[0]), static_cast<uint32_t>(a1[1]));
            *reinterpret_cast<uint2*>(dst + 16u) = make_uint2(static_cast<uint32_t>(a2[0]), static_cast<uint32_t>(a2[1]));
            *reinterpret_cast<uint2*>(dst + 24u) = make_uint2(static_cast<uint32_t>(a3[0]), static_cast<uint32_t>(a3[1]));
        } else if constexpr (RateX2 == 10u) {
            uint32_t w[5];
            fast_load4_rate10(tile0 + lane, 40u, lane, true, w);
            const fast_i32x2_t a0 = fast_decode_tile_rate10<0u, true>(w[0], w[1], lane);
            const fast_i32x2_t a1 = fast_decode_tile_rate10<1u, true>(w[1], w[2], lane);
            const fast_i32x2_t a2 = fast_decode_tile_rate10<2u, true>(w[2], w[3], lane);
            const fast_i32x2_t a3 = fast_decode_tile_rate10<3u, true>(w[3], w[4], lane);
            *reinterpret_cast<uint2*>(dst + 0u) = make_uint2(static_cast<uint32_t>(a0[0]), static_cast<uint32_t>(a0[1]));
            *reinterpret_cast<uint2*>(dst + 8u) = make_uint2(static_cast<uint32_t>(a1[0]), static_cast<uint32_t>(a1[1]));
            *reinterpret_cast<uint2*>(dst + 16u) = make_uint2(static_cast<uint32_t>(a2[0]), static_cast<uint32_t>(a2[1]));
            *reinterpret_cast<uint2*>(dst + 24u) = make_uint2(static_cast<uint32_t>(a3[0]), static_cast<uint32_t>(a3[1]));
        } else if constexpr (RateX2 == 12u) {
            const uint32_t lane_high = lane >> 4u;
            uint32_t w0[3];
            uint32_t w1[3];
            fast_load2_rate12(tile0 + lane, 48u, lane_high, true, w0);
            fast_load2_rate12(tile0 + 96u + lane, 48u, lane_high, true, w1);
            const fast_i32x2_t a0 = fast_decode_tile_rate12<false, true>(w0[0], w0[1], lane);
            const fast_i32x2_t a1 = fast_decode_tile_rate12<true, true>(w0[1], w0[2], lane);
            const fast_i32x2_t a2 = fast_decode_tile_rate12<false, true>(w1[0], w1[1], lane);
            const fast_i32x2_t a3 = fast_decode_tile_rate12<true, true>(w1[1], w1[2], lane);
            *reinterpret_cast<uint2*>(dst + 0u) = make_uint2(static_cast<uint32_t>(a0[0]), static_cast<uint32_t>(a0[1]));
            *reinterpret_cast<uint2*>(dst + 8u) = make_uint2(static_cast<uint32_t>(a1[0]), static_cast<uint32_t>(a1[1]));
            *reinterpret_cast<uint2*>(dst + 16u) = make_uint2(static_cast<uint32_t>(a2[0]), static_cast<uint32_t>(a2[1]));
            *reinterpret_cast<uint2*>(dst + 24u) = make_uint2(static_cast<uint32_t>(a3[0]), static_cast<uint32_t>(a3[1]));
        } else {
        #pragma unroll
        for (uint32_t f = 0u; f < 4u; ++f) {
            const uint32_t* tile = tile0 + f * kWords;
            const uint32_t w0 = tile[i0];
            const uint32_t w1 = tile[(i0 + 1u) % kWords];
            const uint32_t w2 = tile[(i0 + 2u) % kWords];
            uint32_t packed[2] = {0u, 0u};
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t e = off + (i * rate + (rate & 1u)) / 2u + 16u;
                const uint32_t wl = (e - 1u) >> 5u;
                const uint32_t r = 32u - (e - 32u * wl);
                const uint32_t lo = wl == 0u ? w0 : (wl == 1u ? w1 : w2);
                const uint32_t hi = wl == 0u ? 0u : (wl == 1u ? w0 : w1);
                const uint32_t state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
                const uint32_t b3 = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false);
                packed[i >> 2u] |= (b3 >> 2u) << ((i & 3u) * 8u);
            }
            *reinterpret_cast<uint2*>(dst + f * 8u) = make_uint2(packed[0] ^ 0x80808080u, packed[1] ^ 0x80808080u);
        }
        }
    }
}

__global__ void __launch_bounds__(kThreads) exl3_mul24_prefill_super64_gemmd_kernel(
    const int8_t* __restrict__ a, uint32_t a_stride,
    const uint32_t* __restrict__ trellis, int8_t* __restrict__ wshuf,
    uint32_t rows, uint32_t n_stride, uint32_t n_base, uint32_t k,
    const float* __restrict__ rowscale, const int32_t* __restrict__ slots,
    const uint16_t* __restrict__ svh, void* __restrict__ out, uint32_t out_row_stride,
    uint32_t* __restrict__ ctl) {
    (void)n_stride;
    const uint32_t lane = threadIdx.x & 31u, tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t row = lane & 15u, half = lane >> 4u;
    uint32_t bm = blockIdx.x, bn = blockIdx.y;
    if (gridDim.x > 4u) {
        const uint32_t per = 4u * gridDim.y, lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t first = (lin / per) * 4u, r = lin % per, gm = min(gridDim.x - first, 4u);
        bm = first + r % gm; bn = r / gm;
    }
    const uint32_t m0 = bm * kBlockM, n0 = n_base + bn * kBlockN;
    {
        uint32_t* const c = ctl + 3u * (n0 / 256u);
        __shared__ uint32_t s_v;
        for (;;) {
            if (tid == 0u) {
                uint32_t v = __hip_atomic_load(c + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (v < 16u)
                    v = __hip_atomic_fetch_add(c, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_v = v < 16u ? v : 16u;
            }
            ::shelf::kernel::detail::lds_barrier();
            const uint32_t st = __builtin_amdgcn_readfirstlane(s_v);
            ::shelf::kernel::detail::lds_barrier();
            if (st >= 16u) break;
            wdec_strip_g(trellis, wshuf, (n0 / 16u) + st, (n0 / 16u) + st, k, wave, lane);
            __threadfence();
            __syncthreads();
            if (tid == 0u) __hip_atomic_fetch_add(c + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
        }
        if (tid == 0u)
            while (__hip_atomic_load(c + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 16u) __builtin_amdgcn_s_sleep(2);
        __syncthreads();
        __threadfence();
    }

    __shared__ union { int8_t smem[2u * kASize]; int32_t scratch[16u * kBlockN]; } lds;
    const uint32_t wm = wave % kWavesM, wn = wave / kWavesM;
    const uint32_t ntile = n0 / 16u + wn * kTilesN, ksuper = k / kSuperK;
    int32x8_t acc[kTilesM][kTilesN];
    #pragma unroll
    for (uint32_t mt = 0; mt < kTilesM; ++mt)
        #pragma unroll
        for (uint32_t nt = 0; nt < kTilesN; ++nt)
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) acc[mt][nt][i] = 0;
    uint4 ar[kPassA];
    const uint32_t ar0 = tid / kChunks, ac0 = (tid % kChunks) * 16u;
    auto load_a = [&](uint32_t s) {
        const size_t k0 = static_cast<size_t>(s) * kSuperK;
        #pragma unroll
        for (uint32_t p = 0; p < kPassA; ++p) {
            const uint32_t m = min(m0 + ar0 + p * (kThreads / kChunks), rows - 1u);
            ar[p] = *reinterpret_cast<const uint4*>(a + static_cast<size_t>(m) * a_stride + ac0 + k0);
        }
    };
    auto store_a = [&](uint32_t buf) {
        int8_t* da = lds.smem + buf * kASize;
        #pragma unroll
        for (uint32_t p = 0; p < kPassA; ++p) {
            const uint32_t r = ar0 + p * (kThreads / kChunks);
            uint2* d = reinterpret_cast<uint2*>(da + r * kStride + ac0);
            const uint2* v = reinterpret_cast<const uint2*>(&ar[p]);
            d[0] = v[0]; d[1] = v[1];
        }
    };
    int32x2_t w[kTilesN][4];
    const size_t w_nt_stride = static_cast<size_t>(ksuper) * 1024u;
    const int8_t* const w_base = wshuf + static_cast<size_t>(ntile) * w_nt_stride + static_cast<size_t>(lane) * 32u;
    auto load_w_half = [&](uint32_t s, uint32_t h) {
        const size_t s_off = static_cast<size_t>(s) * 1024u + h * 16u;
        #pragma unroll
        for (uint32_t nt = 0; nt < kTilesN; ++nt) {
            const uint4 lo = *reinterpret_cast<const uint4*>(w_base + nt * w_nt_stride + s_off);
            w[nt][h * 2u + 0u][0] = (int32_t)lo.x; w[nt][h * 2u + 0u][1] = (int32_t)lo.y;
            w[nt][h * 2u + 1u][0] = (int32_t)lo.z; w[nt][h * 2u + 1u][1] = (int32_t)lo.w;
        }
    };
    load_a(0u); load_w_half(0u, 0u); load_w_half(0u, 1u); store_a(0u);
    ::shelf::kernel::detail::lds_barrier();
    for (uint32_t s = 0; s < ksuper; ++s) {
        const uint32_t sn = (s + 1u < ksuper) ? (s + 1u) : s;
        load_a(sn);
        const int8_t* pa = lds.smem + (s & 1u) * kASize;
        #pragma unroll
        for (uint32_t ks = 0; ks < kSteps; ++ks) {
            #pragma unroll
            for (uint32_t mt = 0; mt < kTilesM; ++mt) {
                const int32x2_t af = *reinterpret_cast<const int32x2_t*>(
                    pa + (wm * 64u + mt * 16u + row) * kStride + ks * 16u + half * 8u);
                #pragma unroll
                for (uint32_t nt = 0; nt < kTilesN; ++nt)
                    acc[mt][nt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af, true, w[nt][ks], acc[mt][nt], false);
            }
            if (ks == 1u) load_w_half(sn, 0u);
            if (ks + 1u == kSteps) load_w_half(sn, 1u);
        }
        store_a((s + 1u) & 1u);
        ::shelf::kernel::detail::lds_barrier();
    }
    uint32_t* const ob = reinterpret_cast<uint32_t*>(out);
    const uint32_t orow = out_row_stride / 2u;
    #pragma unroll
    for (uint32_t g = 0; g < kGroups; ++g) {
        if (wm == g / kTilesM) {
            const uint32_t mt = g % kTilesM;
            #pragma unroll
            for (uint32_t nt = 0; nt < kTilesN; ++nt)
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i)
                    lds.scratch[(half * 8u + i) * kBlockN + wn * 64u + nt * 16u + row] = acc[mt][nt][i];
        }
        ::shelf::kernel::detail::lds_barrier();
        #pragma unroll
        for (uint32_t rr = 0; rr < 2u; ++rr) {
            const uint32_t rl = wave * 2u + rr, m = m0 + g * 16u + rl;
            if (m >= rows || slots[m] >= 0) continue;
            const float rs = rowscale[m];
            #pragma unroll
            for (uint32_t b = 0; b < 2u; ++b) {
                const uint32_t col = b * 128u + lane * 4u;
                const int4 a4 = *reinterpret_cast<const int4*>(&lds.scratch[rl * kBlockN + col]);
                const uint2 value = rotate_i32_block_bf16(a4, rs, svh, n0 + col, lane);
                uint32_t* dst = ob + static_cast<size_t>(m) * orow + ((n0 + col) >> 1u);
                dst[0] = value.x;
                dst[1] = value.y;
            }
        }
        ::shelf::kernel::detail::lds_barrier();
    }
    {
        uint32_t* const c = ctl + 3u * (n0 / 256u);
        __syncthreads();
        if (tid == 0u && __hip_atomic_fetch_add(c + 2, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1u) {
            __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(c + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(c + 2, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

constexpr uint32_t kPTW = 2u, kPWW = 4u;
constexpr uint32_t kPBN = 128u, kPFK = 64u, kP = 72u;
constexpr int kRbBias = 0x4B400000;
constexpr float kRbBiasF = 12582912.0f;

struct Stage8 { uint4 v, w; };
__device__ __forceinline__ i2v frag_of(const Stage8& s, uint32_t t) {
    const uint2 g[4] = { make_uint2(s.v.x, s.v.y), make_uint2(s.v.z, s.v.w),
                         make_uint2(s.w.x, s.w.y), make_uint2(s.w.z, s.w.w) };
    return i2v{ (int)g[t].x, (int)g[t].y };
}
__device__ __forceinline__ Stage8 stage8_load(const uint8_t* __restrict__ src) {
    Stage8 r; r.v = *(const uint4*)src; r.w = *(const uint4*)(src + 16); return r;
}
__device__ __forceinline__ f8v mma8(i2v a, i2v b, f8v c) {
    return __builtin_bit_cast(f8v, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        true, a, true, b, __builtin_bit_cast(i8v, c), false));
}

template <uint32_t V>
struct PrefillHalfTag {
    static constexpr uint32_t value = V;
};

template <int WPE, int GROUP_M, uint32_t RB_FLUSH, uint32_t RateX2, bool PeerOut = false, uint32_t PTA = 4u, bool OutF32 = false>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(WPE, WPE)))
exl3_mul24_prefill_8a8_rb32_gemmd_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ Sa,
    uint32_t a_stride, uint32_t sa_stride_f,
    const uint32_t* __restrict__ trellis, int8_t* __restrict__ W,
    const uint16_t* __restrict__ svh, void* __restrict__ y_raw, uint32_t y_stride,
    uint32_t* __restrict__ ctl, uint32_t M, uint32_t N, uint32_t K,
    uint32_t c0, float C, const ::shelf::quantization::exl3::RateBlock* rate_blocks,
    uint16_t* __restrict__ peer_y) {
    (void)N;
    static_assert(PTA == 1u || PTA == 2u || PTA == 4u);
    static_assert(!(OutF32 && PeerOut));
    constexpr uint32_t kPBM = PTA * 32u;
    constexpr bool kSwizA = (PTA == 4u);
    constexpr uint32_t kRowBytesA = kSwizA ? 64u : kP;
    uint32_t bm = blockIdx.x, bn = blockIdx.y;
    if (gridDim.x > GROUP_M) {
        const uint32_t per = GROUP_M * gridDim.y, lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t first = (lin / per) * GROUP_M, r = lin % per, gm = min(gridDim.x - first, (uint32_t)GROUP_M);
        bm = first + r % gm; bn = r / gm;
    }
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t m0 = bm * kPBM, n0 = c0 + bn * kPBN;

    {
        uint32_t* const c = ctl + 3u * bn;
        __shared__ uint32_t s_v;
        for (;;) {
            if (tid == 0u) {
                uint32_t v = __hip_atomic_load(c + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (v < 8u)
                    v = __hip_atomic_fetch_add(c, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_v = v < 8u ? v : 8u;
            }
            ::shelf::kernel::detail::lds_barrier();
            const uint32_t st = __builtin_amdgcn_readfirstlane(s_v);
            ::shelf::kernel::detail::lds_barrier();
            if (st >= 8u) break;
            wdec_strip_g<RateX2>(trellis, W, (n0 / 16u) + st, bn * 8u + st, K, wave, lane, rate_blocks);
            __threadfence();
            __syncthreads();
            if (tid == 0u) __hip_atomic_fetch_add(c + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
        }
        if (tid == 0u)
            while (__hip_atomic_load(c + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < 8u) __builtin_amdgcn_s_sleep(2);
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }

    __shared__ __attribute__((aligned(16))) union {
        uint8_t s_a[2][kPBM * kRowBytesA];
        float xs[4096];
    } smem;
    __shared__ float s_as[2][kPBM];
    const uint32_t ww = wave % kPWW, wa = wave / kPWW;
    const uint32_t ksuper = K / 64u, nkb = K / 128u;
    const uint32_t sr = PTA == 4u ? (tid / 2u) : (PTA == 2u ? (tid / 4u) : (tid / 8u));
    const uint32_t sc = PTA == 4u ? ((tid % 2u) * 32u) : (PTA == 2u ? ((tid % 4u) * 16u) : ((tid % 8u) * 8u));
    const uint8_t* const a_blk = A + static_cast<size_t>(m0) * a_stride;
    const uint32_t a_off = (min(m0 + sr, M - 1u) - m0) * a_stride + sc;
    const float* const s_blk = Sa + static_cast<size_t>(m0) * sa_stride_f;
    const uint32_t s_off_bytes =
        (min(m0 + (tid % kPBM), M - 1u) - m0) * sa_stride_f * static_cast<uint32_t>(sizeof(float));
    const uint32_t wt0 = bn * 8u + ww * kPTW;
    const uint8_t* w_wave[kPTW];
#pragma unroll
    for (uint32_t i = 0u; i < kPTW; ++i)
        w_wave[i] = reinterpret_cast<const uint8_t*>(W) + static_cast<size_t>(wt0 + i) * ksuper * 1024u;
    const uint32_t w_lane_off = lane * 32u;
    const uint32_t arow = wa * PTA * 16u;
    const uint32_t st_off = sr * kRowBytesA + sc;
    const uint32_t swiz_st0 = (sr * 4u + ((tid & 1u) ^ ((sr >> 1u) & 3u))) * 16u;
    const uint32_t swiz_st1 = swiz_st0 ^ 32u;
    const uint32_t b_row0 = arow + (lane & 15u);
    const uint32_t b_swiz_mask = (b_row0 >> 1u) & 3u;
    const uint32_t b_q0 = (lane >> 4u) * 2u;
    const uint32_t b_off_kp0 = (b_row0 * 4u + (b_q0 ^ b_swiz_mask)) * 16u;
    const uint32_t b_off_kp1 = b_off_kp0 ^ 16u;
    const uint32_t b_off = b_row0 * kRowBytesA + (lane >> 4u) * 8u;

    f8v raw[kPTW][PTA], out[kPTW][PTA];
    float corr[PTA];
#pragma unroll
    for (uint32_t i = 0u; i < kPTW; ++i)
#pragma unroll
        for (uint32_t j = 0u; j < PTA; ++j)
            for (int t = 0; t < 8; ++t) { out[i][j][t] = 0.0f; raw[i][j][t] = 0.0f; }
#pragma unroll
    for (uint32_t j = 0u; j < PTA; ++j) corr[j] = 0.0f;

    using PaType = std::conditional_t<PTA == 4u, Stage8, std::conditional_t<PTA == 2u, uint4, uint2>>;
    auto load_pa = [&](const uint8_t* base) -> PaType {
        if constexpr (PTA == 4u) return stage8_load(base + a_off);
        else if constexpr (PTA == 2u) return *reinterpret_cast<const uint4*>(base + a_off);
        else return *reinterpret_cast<const uint2*>(base + a_off);
    };
    auto store_pa = [&](uint32_t half, const PaType& v) {
        if constexpr (kSwizA) {
            uint8_t* const base = smem.s_a[half];
            const uint4 rv = v.v, rw = v.w;
            *reinterpret_cast<uint4*>(base + swiz_st0) = make_uint4(rv.x, rv.y, rw.x, rw.y);
            *reinterpret_cast<uint4*>(base + swiz_st1) = make_uint4(rv.z, rv.w, rw.z, rw.w);
        } else if constexpr (PTA == 2u) {
            uint8_t* const dst = smem.s_a[half] + st_off;
            *reinterpret_cast<uint2*>(dst + 0u) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(dst + 8u) = make_uint2(v.z, v.w);
        } else {
            uint8_t* const dst = smem.s_a[half] + st_off;
            *reinterpret_cast<uint2*>(dst) = v;
        }
    };
    auto ld_b = [&](uint32_t half, uint32_t j, uint32_t ks) -> i2v {
        const uint2 v = *reinterpret_cast<const uint2*>(
            smem.s_a[half] + b_off + j * (16u * kRowBytesA) + ks * 16u);
        return i2v{ static_cast<int>(v.x), static_cast<int>(v.y) };
    };

    PaType pa = load_pa(a_blk);
    Stage8 w0[kPTW], w1[kPTW];
#pragma unroll
    for (uint32_t i = 0u; i < kPTW; ++i) w0[i] = stage8_load(w_wave[i] + w_lane_off);
    s_as[0][tid % kPBM] = *reinterpret_cast<const float*>(
        reinterpret_cast<const uint8_t*>(s_blk) + s_off_bytes);
    float scn = *reinterpret_cast<const float*>(
        reinterpret_cast<const uint8_t*>(s_blk + min(1u, nkb - 1u)) + s_off_bytes);
    store_pa(0u, pa);

    auto tile = [&](uint32_t kb, auto half_c, auto do_pf_c, auto wr_sas_c,
                    Stage8 (&cur)[kPTW], Stage8 (&nxt)[kPTW]) {
        constexpr uint32_t H = decltype(half_c)::value;
        constexpr bool kPf = decltype(do_pf_c)::value;
        constexpr bool kWrSas = decltype(wr_sas_c)::value;
        constexpr bool kStageNext = (H == 0u);
        ::shelf::kernel::detail::lds_barrier();
        if constexpr (kPf) {
            const uint32_t c1 = kb * 128u + (H + 1u) * kPFK;
            pa = load_pa(a_blk + c1);
#pragma unroll
            for (uint32_t i = 0u; i < kPTW; ++i)
                nxt[i] = stage8_load((w_wave[i] + static_cast<size_t>(c1 >> 6u) * 1024u) + w_lane_off);
            if constexpr (H == 1u)
                scn = *reinterpret_cast<const float*>(
                    reinterpret_cast<const uint8_t*>(s_blk + min(kb + 2u, nkb - 1u)) + s_off_bytes);
        }
        if constexpr (kSwizA) {
            uint4 b0[PTA];
#pragma unroll
            for (uint32_t j = 0u; j < PTA; ++j)
                b0[j] = *reinterpret_cast<const uint4*>(smem.s_a[H] + b_off_kp0 + j * 1024u);
#pragma unroll
            for (uint32_t i = 0u; i < kPTW; ++i) {
                const i2v af = frag_of(cur[i], 0u);
#pragma unroll
                for (uint32_t j = 0u; j < PTA; ++j) {
                    const i2v bf{ static_cast<int>(b0[j].x), static_cast<int>(b0[j].y) };
                    raw[i][j] = mma8(af, bf, (H == 0u) ? __builtin_bit_cast(f8v, (i8v)(kRbBias)) : raw[i][j]);
                }
            }
            uint4 b1[PTA];
#pragma unroll
            for (uint32_t j = 0u; j < PTA; ++j)
                b1[j] = *reinterpret_cast<const uint4*>(smem.s_a[H] + b_off_kp1 + j * 1024u);
#pragma unroll
            for (uint32_t i = 0u; i < kPTW; ++i) {
                const i2v af = frag_of(cur[i], 1u);
#pragma unroll
                for (uint32_t j = 0u; j < PTA; ++j) {
                    const i2v bf{ static_cast<int>(b0[j].z), static_cast<int>(b0[j].w) };
                    raw[i][j] = mma8(af, bf, raw[i][j]);
                }
            }
#pragma unroll
            for (uint32_t i = 0u; i < kPTW; ++i) {
                const i2v af = frag_of(cur[i], 2u);
#pragma unroll
                for (uint32_t j = 0u; j < PTA; ++j) {
                    const i2v bf{ static_cast<int>(b1[j].x), static_cast<int>(b1[j].y) };
                    raw[i][j] = mma8(af, bf, raw[i][j]);
                }
            }
            raw[0][0] = mma8(frag_of(cur[0], 3u), i2v{ static_cast<int>(b1[0].z), static_cast<int>(b1[0].w) }, raw[0][0]);
            if constexpr (kStageNext) {
                store_pa(1u, pa);
                if constexpr (kWrSas) s_as[(kb + 1u) & 1u][tid % kPBM] = scn;
            }
#pragma unroll
            for (uint32_t i = 0u; i < kPTW; ++i) {
                const i2v af = frag_of(cur[i], 3u);
#pragma unroll
                for (uint32_t j = 0u; j < PTA; ++j)
                    if (i != 0u || j != 0u) {
                        const i2v bf{ static_cast<int>(b1[j].z), static_cast<int>(b1[j].w) };
                        raw[i][j] = mma8(af, bf, raw[i][j]);
                    }
            }
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
            if constexpr (kPf)
                __builtin_amdgcn_sched_group_barrier(0x020, 2, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);
            if constexpr (kPf)
                __builtin_amdgcn_sched_group_barrier(0x020, 2, 0);
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);
            if constexpr (kPf)
                __builtin_amdgcn_sched_group_barrier(0x020, H == 1u ? 3 : 2, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);
            if constexpr (kStageNext) {
                __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
                __builtin_amdgcn_sched_group_barrier(0x200, kWrSas ? 3 : 2, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 7, 0);
            } else {
                __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);
            }
            __builtin_amdgcn_sched_barrier(0);
        } else {
#pragma unroll
            for (uint32_t ks = 0u; ks < 3u; ++ks) {
                i2v bf[PTA];
#pragma unroll
                for (uint32_t j = 0u; j < PTA; ++j) bf[j] = ld_b(H, j, ks);
#pragma unroll
                for (uint32_t i = 0u; i < kPTW; ++i) {
                    const i2v af = frag_of(cur[i], ks);
#pragma unroll
                    for (uint32_t j = 0u; j < PTA; ++j)
                        raw[i][j] = mma8(af, bf[j], (H == 0u && ks == 0u) ? __builtin_bit_cast(f8v, (i8v)(kRbBias)) : raw[i][j]);
                }
            }
            {
                constexpr uint32_t ks = 3u;
                i2v bf[PTA];
#pragma unroll
                for (uint32_t j = 0u; j < PTA; ++j) bf[j] = ld_b(H, j, ks);
                raw[0][0] = mma8(frag_of(cur[0], ks), bf[0], raw[0][0]);
                if constexpr (kStageNext) {
                    store_pa(1u, pa);
                    if constexpr (kWrSas) s_as[(kb + 1u) & 1u][tid % kPBM] = scn;
                }
#pragma unroll
                for (uint32_t i = 0u; i < kPTW; ++i) {
                    const i2v af = frag_of(cur[i], ks);
#pragma unroll
                    for (uint32_t j = 0u; j < PTA; ++j)
                        if (i != 0u || j != 0u) raw[i][j] = mma8(af, bf[j], raw[i][j]);
                }
            }
        }
    };

    auto run_block = [&](uint32_t kb, auto has_next_c) {
        constexpr bool kHasNext = decltype(has_next_c)::value;
        tile(kb, PrefillHalfTag<0u>{}, std::true_type{}, has_next_c, w0, w1);
        tile(kb, PrefillHalfTag<1u>{}, has_next_c, std::false_type{}, w1, w0);
        if (kb % RB_FLUSH == 0u && kb) {
#pragma unroll
            for (uint32_t i = 0u; i < kPTW; ++i)
#pragma unroll
                for (uint32_t j = 0u; j < PTA; ++j)
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) out[i][j][t] = __builtin_fmaf(-kRbBiasF, corr[j], out[i][j][t]);
#pragma unroll
            for (uint32_t j = 0u; j < PTA; ++j) corr[j] = 0.0f;
        }
        float asv[PTA];
#pragma unroll
        for (uint32_t j = 0u; j < PTA; ++j) {
            asv[j] = s_as[kb & 1u][arow + j * 16u + (lane & 15u)];
            corr[j] += asv[j];
        }
#pragma unroll
        for (uint32_t i = 0u; i < kPTW; ++i) {
#pragma unroll
            for (uint32_t j = 0u; j < PTA; ++j) {
                const float as = asv[j];
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) out[i][j][t] = __builtin_fmaf(raw[i][j][t], as, out[i][j][t]);
            }
            if constexpr (kHasNext) {
                if (i == 0u) store_pa(0u, pa);
            }
        }
    };

    for (uint32_t kb = 0u; kb + 1u < nkb; ++kb) run_block(kb, std::true_type{});
    run_block(nkb - 1u, std::false_type{});

    const float sgn_h = (lane & 16u) ? -1.0f : 1.0f;
    float* const xs = smem.xs;
    ::shelf::kernel::detail::lds_barrier();
#pragma unroll
    for (uint32_t j = 0; j < PTA; ++j) {
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i) {
            f8v& v = out[i][j];
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) v[t] = __builtin_fmaf(-kRbBiasF, corr[j], v[t]);
#pragma unroll
            for (uint32_t s = 1; s < 8; s <<= 1)
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t)
                    if (!(t & s)) { const float a = v[t], b = v[t + s]; v[t] = a + b; v[t + s] = a - b; }
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) v[t] = __builtin_fmaf(v[t], sgn_h, x16_g(v[t]));
        }
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) {
            const float a = out[0][j][t], b = out[1][j][t];
            out[0][j][t] = a + b; out[1][j][t] = a - b;
        }
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i) {
            float* const d = xs + (((wa * kPWW + ww) * kPTW + i) * 32u + lane) * 8u;
            *(f4v*)d = f4v{ out[i][j][0], out[i][j][1], out[i][j][2], out[i][j][3] };
            *(f4v*)(d + 4) = f4v{ out[i][j][4], out[i][j][5], out[i][j][6], out[i][j][7] };
        }
        ::shelf::kernel::detail::lds_barrier();
        const uint32_t m = m0 + arow + j * 16u + (lane & 15u);
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i) {
            float r[8] = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (uint32_t w2 = 0; w2 < kPWW; ++w2) {
                const float sg = (__builtin_popcount(ww & w2) & 1) ? -1.0f : 1.0f;
                const float* const s = xs + (((wa * kPWW + w2) * kPTW + i) * 32u + lane) * 8u;
                const f4v a = *(const f4v*)s, b = *(const f4v*)(s + 4);
#pragma unroll
                for (uint32_t t = 0; t < 4; ++t) {
                    r[t] = __builtin_fmaf(sg, a[t], r[t]);
                    r[4 + t] = __builtin_fmaf(sg, b[t], r[4 + t]);
                }
            }
            if (m < M) {
                const uint32_t col = n0 + (ww * kPTW + i) * 16u + (lane >> 4) * 8u;
                const uint4 sv_raw = *(const uint4*)(svh + col);
                const uint32_t sw[4] = { sv_raw.x, sv_raw.y, sv_raw.z, sv_raw.w };
                float o[8];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float s0 = (float)__builtin_bit_cast(_Float16, (uint16_t)(sw[q] & 0xFFFFu));
                    const float s1 = (float)__builtin_bit_cast(_Float16, (uint16_t)(sw[q] >> 16));
                    o[2 * q]     = (r[2 * q]     * C) * s0;
                    o[2 * q + 1] = (r[2 * q + 1] * C) * s1;
                }
                if constexpr (OutF32) {
                    float* const y_f32 = reinterpret_cast<float*>(y_raw) + (size_t)m * y_stride + col;
                    if ((y_stride & 3u) == 0u && (reinterpret_cast<uintptr_t>(y_raw) & 15u) == 0u) {
                        *(float4*)(y_f32 + 0u) = make_float4(o[0], o[1], o[2], o[3]);
                        *(float4*)(y_f32 + 4u) = make_float4(o[4], o[5], o[6], o[7]);
                    } else {
#pragma unroll
                        for (int q = 0; q < 8; ++q) y_f32[q] = o[q];
                    }
                } else {
                    uint16_t* const y = reinterpret_cast<uint16_t*>(y_raw);
                    const uint4 out_v = make_uint4(
                        bf16x2_rne_g(o[0], o[1]), bf16x2_rne_g(o[2], o[3]),
                        bf16x2_rne_g(o[4], o[5]), bf16x2_rne_g(o[6], o[7]));
                    if ((y_stride & 7u) == 0u && (reinterpret_cast<uintptr_t>(y) & 15u) == 0u) {
                        *(uint4*)(y + (size_t)m * y_stride + col) = out_v;
                        if constexpr (PeerOut) {
                            *(uint4*)(peer_y + (size_t)m * y_stride + col) = out_v;
                        }
                    } else {
                        uint32_t* const d32 = reinterpret_cast<uint32_t*>(y + (size_t)m * y_stride + col);
                        d32[0] = out_v.x; d32[1] = out_v.y; d32[2] = out_v.z; d32[3] = out_v.w;
                        if constexpr (PeerOut) {
                            uint32_t* const p32 = reinterpret_cast<uint32_t*>(peer_y + (size_t)m * y_stride + col);
                            p32[0] = out_v.x; p32[1] = out_v.y; p32[2] = out_v.z; p32[3] = out_v.w;
                        }
                    }
                }
            }
        }
        ::shelf::kernel::detail::lds_barrier();
    }
    {
        uint32_t* const c = ctl + 3u * bn;
        __syncthreads();
        if (tid == 0u && __hip_atomic_fetch_add(c + 2, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1u) {
            __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(c + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(c + 2, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    if constexpr (PeerOut) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

}

hipError_t launch_exl3_mul24_prefill_super64_gemmd(
    const int8_t* codes, uint32_t code_stride, const uint16_t* trellis, uint32_t bits,
    int8_t* weights_dense, uint32_t* ctl, const float* rowscale, const int32_t* slots,
    const uint16_t* svh, void* out, uint32_t out_row_stride, uint32_t rows, uint32_t n,
    uint32_t k, hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (!codes || !trellis || !weights_dense || !ctl || !rowscale || !slots || !svh || !out)
        return hipErrorInvalidValue;
    if (n == 0u || k == 0u || code_stride < k || out_row_stride < n || bits != 4u ||
        (n % kBlockN) != 0u || (k % kSuperK) != 0u ||
        (code_stride % 16u) != 0u || (out_row_stride % 2u) != 0u)
        return hipErrorInvalidValue;
    const uint32_t nb = n / kBlockN;
    const uint32_t gm = 1u + (rows - 1u) / kBlockM;
    uint32_t parts = static_cast<uint32_t>(fminf(static_cast<float>(gm) * nb * k * 3.0e-7f / 0.84f, 15.0f)) + 1u;
    const uint32_t nbp = (nb + parts - 1u) / parts;
    const uint32_t* const trellis32 = reinterpret_cast<const uint32_t*>(trellis);
    for (uint32_t b0 = 0u; b0 < nb; b0 += nbp) {
        const uint32_t nbc = nb - b0 < nbp ? nb - b0 : nbp;
        prefill_gemmd_detail::exl3_mul24_prefill_super64_gemmd_kernel<<<dim3(gm, nbc), kThreads, 0, stream>>>(
            codes, code_stride, trellis32, weights_dense, rows, n, b0 * kBlockN, k,
            rowscale, slots, svh, out, out_row_stride, ctl);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
    }
    return hipSuccess;
}

hipError_t launch_exl3_mul24_prefill_8a8_rb32_gemmd(
    const int8_t* codes, const float* scales, uint32_t code_stride, uint32_t scale_stride_bytes,
    const uint16_t* trellis, uint32_t bits, int8_t* weights_dense, uint32_t* ctl,
    const uint16_t* svh, void* out, uint32_t out_row_stride, uint32_t rows, uint32_t n,
    uint32_t k, hipStream_t stream, bool split_cols, bool half, const ::shelf::quantization::exl3::RateBlock* rate_blocks,
    void* peer_out, bool out_f32, uint64_t dense_bytes) {
    if (rows == 0u) return hipSuccess;
    if (!codes || !scales || !trellis || !weights_dense || !ctl || !svh || !out)
        return hipErrorInvalidValue;
    if (n == 0u || k == 0u || code_stride < k || out_row_stride < n ||
        (rate_blocks ? bits != 0u || half : (half ? bits < 2u || bits > 4u : (bits != 4u && bits != 5u && bits != 6u))) ||
        (n % 128u) != 0u || (k % 128u) != 0u ||
        (code_stride % 16u) != 0u || (scale_stride_bytes % 4u) != 0u || scale_stride_bytes / 4u < k / 128u ||
        (!out_f32 && (out_row_stride % 2u) != 0u) ||
        (out_f32 && (peer_out != nullptr || rate_blocks != nullptr || half || (bits != 4u && bits != 6u))))
        return hipErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(codes) | reinterpret_cast<uintptr_t>(weights_dense) |
          reinterpret_cast<uintptr_t>(svh)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(trellis) | reinterpret_cast<uintptr_t>(out) |
          reinterpret_cast<uintptr_t>(scales) | reinterpret_cast<uintptr_t>(ctl)) & 3u) != 0u)
        return hipErrorInvalidValue;
    if (peer_out != nullptr && ((reinterpret_cast<uintptr_t>(peer_out) & 15u) != 0u ||
                                (out_row_stride & 7u) != 0u))
        return hipErrorInvalidValue;
    const uint32_t nb = n / 128u;
    const uint32_t gm = 1u + (rows - 1u) / 128u;
    const uint32_t sa_stride_f = scale_stride_bytes >> 2u;
    const float C = prefill_gemmd_detail::kGridStepG * prefill_gemmd_detail::kInvSqrt128G;
    const uint32_t* const trellis32 = reinterpret_cast<const uint32_t*>(trellis);
    uint16_t* const peer16 = reinterpret_cast<uint16_t*>(peer_out);
    uint32_t parts = 1u;
    if (split_cols) {
        parts = static_cast<uint32_t>(fminf(static_cast<float>(gm) * (n / 256u) * k * 3.0e-7f / 0.84f, 15.0f)) + 1u;
    }
    uint32_t nbp = (nb + parts - 1u) / parts;
    if (dense_bytes != 0u) {
        const uint64_t bytes_per_nb = 128ull * static_cast<uint64_t>(k);
        const uint32_t max_nbc = static_cast<uint32_t>(std::min<uint64_t>(nb, dense_bytes / bytes_per_nb));
        if (max_nbc == 0u) return hipErrorInvalidValue;
        if (nbp > max_nbc) nbp = max_nbc;
    }
    for (uint32_t b0 = 0u; b0 < nb; b0 += nbp) {
        const uint32_t nbc = nb - b0 < nbp ? nb - b0 : nbp;
        const uint32_t pta = dense_bytes == 0u ? (nbc <= 4u && rows > 64u ? 2u : 4u)
                           : (rows <= 64u) ? (nbc <= 32u ? 1u : 2u)
                           : (rows <= 128u ? (nbc <= 16u ? 1u : 2u)
                                           : (rows <= 256u ? (nbc <= 16u ? 2u : 4u)
                                                           : (nbc <= 4u ? 2u : 4u)));
        const uint32_t gm_launch = pta == 1u ? (1u + (rows - 1u) / 32u)
                                 : (pta == 2u ? (1u + (rows - 1u) / 64u) : gm);
        auto launch_bf16 = [&]<uint32_t RateX2>() {
            if (pta == 1u) {
                if (peer16 != nullptr) {
                    prefill_gemmd_detail::exl3_mul24_prefill_8a8_rb32_gemmd_kernel<8, 8, 8u, RateX2, true, 1u, false><<<dim3(gm_launch, nbc), 256, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(codes), scales, code_stride, sa_stride_f,
                        trellis32, weights_dense, svh, out, out_row_stride, ctl, rows, n, k, b0 * 128u, C, rate_blocks, peer16);
                } else {
                    prefill_gemmd_detail::exl3_mul24_prefill_8a8_rb32_gemmd_kernel<8, 8, 8u, RateX2, false, 1u, false><<<dim3(gm_launch, nbc), 256, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(codes), scales, code_stride, sa_stride_f,
                        trellis32, weights_dense, svh, out, out_row_stride, ctl, rows, n, k, b0 * 128u, C, rate_blocks, nullptr);
                }
            } else if (pta == 2u) {
                if (peer16 != nullptr) {
                    prefill_gemmd_detail::exl3_mul24_prefill_8a8_rb32_gemmd_kernel<8, 8, 8u, RateX2, true, 2u, false><<<dim3(gm_launch, nbc), 256, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(codes), scales, code_stride, sa_stride_f,
                        trellis32, weights_dense, svh, out, out_row_stride, ctl, rows, n, k, b0 * 128u, C, rate_blocks, peer16);
                } else {
                    prefill_gemmd_detail::exl3_mul24_prefill_8a8_rb32_gemmd_kernel<8, 8, 8u, RateX2, false, 2u, false><<<dim3(gm_launch, nbc), 256, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(codes), scales, code_stride, sa_stride_f,
                        trellis32, weights_dense, svh, out, out_row_stride, ctl, rows, n, k, b0 * 128u, C, rate_blocks, nullptr);
                }
            } else if (peer16 != nullptr) {
                prefill_gemmd_detail::exl3_mul24_prefill_8a8_rb32_gemmd_kernel<6, 8, 8u, RateX2, true, 4u, false><<<dim3(gm_launch, nbc), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(codes), scales, code_stride, sa_stride_f,
                    trellis32, weights_dense, svh, out, out_row_stride, ctl, rows, n, k, b0 * 128u, C, rate_blocks, peer16);
            } else {
                prefill_gemmd_detail::exl3_mul24_prefill_8a8_rb32_gemmd_kernel<6, 8, 8u, RateX2, false, 4u, false><<<dim3(gm_launch, nbc), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(codes), scales, code_stride, sa_stride_f,
                    trellis32, weights_dense, svh, out, out_row_stride, ctl, rows, n, k, b0 * 128u, C, rate_blocks, nullptr);
            }
        };
        auto launch_f32 = [&]<uint32_t RateX2>() {
            if (pta == 1u) {
                prefill_gemmd_detail::exl3_mul24_prefill_8a8_rb32_gemmd_kernel<8, 8, 8u, RateX2, false, 1u, true><<<dim3(gm_launch, nbc), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(codes), scales, code_stride, sa_stride_f,
                    trellis32, weights_dense, svh, out, out_row_stride, ctl, rows, n, k, b0 * 128u, C, nullptr, nullptr);
            } else if (pta == 2u) {
                prefill_gemmd_detail::exl3_mul24_prefill_8a8_rb32_gemmd_kernel<8, 8, 8u, RateX2, false, 2u, true><<<dim3(gm_launch, nbc), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(codes), scales, code_stride, sa_stride_f,
                    trellis32, weights_dense, svh, out, out_row_stride, ctl, rows, n, k, b0 * 128u, C, nullptr, nullptr);
            } else {
                prefill_gemmd_detail::exl3_mul24_prefill_8a8_rb32_gemmd_kernel<6, 8, 8u, RateX2, false, 4u, true><<<dim3(gm_launch, nbc), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(codes), scales, code_stride, sa_stride_f,
                    trellis32, weights_dense, svh, out, out_row_stride, ctl, rows, n, k, b0 * 128u, C, nullptr, nullptr);
            }
        };
        if (out_f32) {
            if (bits == 6u) launch_f32.template operator()<12u>();
            else launch_f32.template operator()<8u>();
        } else {
            switch (rate_blocks ? 0u : 2u * bits + half) {
                case 0u: launch_bf16.template operator()<0u>(); break;
                case 5u: launch_bf16.template operator()<5u>(); break;
                case 7u: launch_bf16.template operator()<7u>(); break;
                case 8u: launch_bf16.template operator()<8u>(); break;
                case 9u: launch_bf16.template operator()<9u>(); break;
                case 10u: launch_bf16.template operator()<10u>(); break;
                case 12u: launch_bf16.template operator()<12u>(); break;
            }
        }
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
    }
    return hipSuccess;
}

}  // namespace shelf::kernel
