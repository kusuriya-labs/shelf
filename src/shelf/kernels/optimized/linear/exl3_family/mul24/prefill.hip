#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace shelf::kernel {
namespace {
using namespace exl3_detail;
using namespace exl3_detail::mul24;

__global__ void __launch_bounds__(256) exl3_mul24_rowstat_kernel(
    const float* __restrict__ scales,
    float* __restrict__ rowscale,
    int32_t* __restrict__ slots,
    const uint32_t scale_row_stride_floats,
    const uint32_t groups,
    const float share) {
    __shared__ float red[2][8];
    const uint32_t m = blockIdx.x;
    const uint32_t t = threadIdx.x;
    float peak = 0.0f, sq = 0.0f;
    for (uint32_t g = t; g < groups; g += 256u) {
        const float sg = scales[static_cast<size_t>(m) * scale_row_stride_floats + g];
        peak = fmaxf(peak, sg);
        sq += sg * sg;
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        peak = fmaxf(peak, __shfl_xor(peak, off));
        sq += __shfl_xor(sq, off);
    }
    if ((t & 31u) == 0u) { red[0][t >> 5u] = peak; red[1][t >> 5u] = sq; }
    __syncthreads();
    if (t == 0u) {
        float pk = red[0][0], sm = red[1][0];
        for (uint32_t i = 1u; i < 8u; ++i) { pk = fmaxf(pk, red[0][i]); sm += red[1][i]; }
        rowscale[m] = pk;
        slots[m] = (pk > 0.0f && pk * pk > share * sm) ? 1 : -1;
    }
}

__global__ void __launch_bounds__(1024) exl3_mul24_rowslot_kernel(
    int32_t* __restrict__ slots,
    uint32_t* __restrict__ count,
    const uint32_t rows,
    const uint32_t cap) {
    __shared__ uint32_t partial[1024];
    const uint32_t t = threadIdx.x;
    const uint32_t per = (rows + 1023u) / 1024u;
    const uint32_t lo = min(rows, t * per), hi = min(rows, lo + per);
    uint32_t c = 0u;
    for (uint32_t m = lo; m < hi; ++m) c += slots[m] >= 0 ? 1u : 0u;
    partial[t] = c;
    __syncthreads();
    if (t == 0u) {
        uint32_t run = 0u;
        for (uint32_t i = 0u; i < 1024u; ++i) { const uint32_t v = partial[i]; partial[i] = run; run += v; }
        count[0] = min(run, cap);
    }
    __syncthreads();
    uint32_t next = partial[t];
    for (uint32_t m = lo; m < hi; ++m) {
        if (slots[m] < 0) continue;
        slots[m] = next < cap ? static_cast<int32_t>(next) : -1;
        ++next;
    }
}

__global__ void __launch_bounds__(256) exl3_mul24_rowfinish_kernel(
    int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ rowscale,
    const int32_t* __restrict__ slots,
    int8_t* __restrict__ codes_f,
    float* __restrict__ scales_f,
    const uint32_t code_row_stride,
    const uint32_t scale_row_stride_floats,
    const uint32_t k) {
    const uint32_t m = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const int32_t slot = slots[m];
    int8_t* row = codes + static_cast<size_t>(m) * code_row_stride;
    const float* srow = scales + static_cast<size_t>(m) * scale_row_stride_floats;
    if (slot >= 0) {
        int8_t* dst = codes_f + static_cast<size_t>(slot) * code_row_stride;
        for (uint32_t i = t; i < k; i += 256u) dst[i] = row[i];
        float* sdst = scales_f + static_cast<size_t>(slot) * scale_row_stride_floats;
        for (uint32_t g = t; g < k / kBlock; g += 256u) sdst[g] = srow[g];
        return;
    }
    const float peak = rowscale[m];
    if (peak <= 0.0f) return;
    for (uint32_t i = t; i < k; i += 256u) {
        const float ratio = srow[i / kBlock] / peak;
        if (ratio == 1.0f) continue;
        row[i] = static_cast<int8_t>(static_cast<int>(rintf(static_cast<float>(row[i]) * ratio)));
    }
}

// trellis -> dense int8 weights. kLayout 1 keeps the trellis layout (one 256-byte 16x16 tile per
// (n tile, k tile), lane l owning its eight weights), which makes a WMMA B fragment one contiguous
// 256-byte read; 0 is [n][k] (k contiguous) for a hipBLASLt int8 GEMM with A transposed; 2 is the
// prefill tile's 64-K supertile (per (n tile, 64-K), 1 KiB: lane l's 32 bytes are its four k16
// fragments). One wave per 16x16 tile, the same lane / window / decode as the gemm kernel: lane l
// holds column n = l % 16 and the eight k rows 8 * (l / 16) .. +7 of the tile.
template <int BITS, int kLayout, bool InputKMajor = false>
__global__ void __launch_bounds__(256) exl3_mul24_recon_kernel(
    const uint32_t* __restrict__ trellis,
    int8_t* __restrict__ dense,
    const uint32_t k) {
    constexpr uint32_t kWords = 8u * BITS;
    constexpr uint32_t kBits = 256u * BITS;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kt = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t nt = blockIdx.y;
    const uint32_t base_bit = (lane * 8u * BITS + BITS + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    size_t tile_index = InputKMajor ? static_cast<size_t>(kt) * gridDim.y + nt : static_cast<size_t>(nt) * (k >> 4u) + kt;
    const uint32_t* tile = trellis + tile_index * kWords;
    const uint32_t w0 = tile[i0];
    const uint32_t w1 = tile[(i0 + 1u) % kWords];
    const uint32_t w2 = tile[(i0 + 2u) % kWords];
    uint32_t packed[2] = {0u, 0u};
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t e = off + i * BITS + 16u;
        const uint32_t wl = (e - 1u) >> 5u;
        const uint32_t r = 32u - (e - 32u * wl);
        const uint32_t lo = wl == 0u ? w0 : (wl == 1u ? w1 : w2);
        const uint32_t hi = wl == 0u ? 0u : (wl == 1u ? w0 : w1);
        const uint32_t state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
        const uint32_t b3 = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false);
        packed[i >> 2u] |= (b3 >> 2u) << ((i & 3u) * 8u);
    }
    uint2 v;
    v.x = packed[0] ^ 0x80808080u;
    v.y = packed[1] ^ 0x80808080u;
    int8_t* dst = kLayout == 1
        ? dense + (static_cast<size_t>(nt) * (k >> 4u) + kt) * 256u + static_cast<size_t>(lane) * 8u
        : kLayout == 2
        ? dense + (static_cast<size_t>(nt) * (k >> 6u) + (kt >> 2u)) * 1024u +
              static_cast<size_t>(lane) * 32u + (kt & 3u) * 8u
        : dense + static_cast<size_t>(nt * 16u + (lane & 15u)) * k + kt * 16u + (lane >> 4u) * 8u;
    *reinterpret_cast<uint2*>(dst) = v;

}
// One wave decodes four consecutive 16x16 tiles of one n tile and stores 32 contiguous
// bytes a lane: the super64 plane's (n tile, 64-K) KiB arrives in one coalesced write.
template <int BITS>
__global__ void __launch_bounds__(256) exl3_mul24_recon_x4_kernel(
    const uint32_t* __restrict__ trellis,
    int8_t* __restrict__ dense,
    const uint32_t k) {
    constexpr uint32_t kWords = 8u * BITS;
    constexpr uint32_t kBits = 256u * BITS;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kt0 = (blockIdx.x * 8u + (threadIdx.x >> 5u)) * 4u;
    const uint32_t nt = blockIdx.y;
    const uint32_t base_bit = (lane * 8u * BITS + BITS + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t* const tile0 = trellis + (static_cast<size_t>(nt) * (k >> 4u) + kt0) * kWords;
    int8_t* const dst = dense + (static_cast<size_t>(nt) * (k >> 6u) + (kt0 >> 2u)) * 1024u +
                        static_cast<size_t>(lane) * 32u;
    if constexpr (BITS == 5) {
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
    } else if constexpr (BITS == 6) {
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
            const uint32_t e = off + i * BITS + 16u;
            const uint32_t wl = (e - 1u) >> 5u;
            const uint32_t r = 32u - (e - 32u * wl);
            const uint32_t lo = wl == 0u ? w0 : (wl == 1u ? w1 : w2);
            const uint32_t hi = wl == 0u ? 0u : (wl == 1u ? w0 : w1);
            const uint32_t state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
            const uint32_t b3 = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false);
            packed[i >> 2u] |= (b3 >> 2u) << ((i & 3u) * 8u);
        }
        const uint2 v = make_uint2(packed[0] ^ 0x80808080u, packed[1] ^ 0x80808080u);
        *reinterpret_cast<uint2*>(dst + f * 8u) = v;
    }
    }
}

}  // namespace

hipError_t launch_exl3_mul24_rowscale(
    int8_t* codes, const float* scales, float* rowscale, int32_t* slots, uint32_t* count, int8_t* codes_f,
    float* scales_f, uint32_t rows, uint32_t cap, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, float share, hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (k == 0u || (k % kBlock) != 0u || (scale_row_stride_bytes % 4u) != 0u)
        return hipErrorInvalidValue;
    exl3_mul24_rowstat_kernel<<<rows, 256, 0, stream>>>(
        scales, rowscale, slots, scale_row_stride_bytes / 4u, k / kBlock, share);
    exl3_mul24_rowslot_kernel<<<1, 1024, 0, stream>>>(slots, count, rows, cap);
    exl3_mul24_rowfinish_kernel<<<rows, 256, 0, stream>>>(
        codes, scales, rowscale, slots, codes_f, scales_f, code_row_stride_bytes,
        scale_row_stride_bytes / 4u, k);
    return hipGetLastError();
}

template <int kLayout>
hipError_t launch_recon(const uint16_t* trellis, uint32_t bits, int8_t* dense, uint32_t n, uint32_t k,
                        hipStream_t stream) {
    if ((n % 16u) != 0u || (k % kBlock) != 0u) return hipErrorInvalidValue;
    const dim3 grid(k / 128u, n / 16u);
    const uint32_t* t32 = reinterpret_cast<const uint32_t*>(trellis);
    switch (bits) {
        case 1: exl3_mul24_recon_kernel<1, kLayout><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 2: exl3_mul24_recon_kernel<2, kLayout><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 3: exl3_mul24_recon_kernel<3, kLayout><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 4: exl3_mul24_recon_kernel<4, kLayout><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 5: exl3_mul24_recon_kernel<5, kLayout><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 6: exl3_mul24_recon_kernel<6, kLayout><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 7: exl3_mul24_recon_kernel<7, kLayout><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 8: exl3_mul24_recon_kernel<8, kLayout><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

hipError_t launch_exl3_mul24_recon(const uint16_t* trellis, uint32_t bits, int8_t* dense, uint32_t n, uint32_t k,
                                  hipStream_t stream) {
    return launch_recon<0>(trellis, bits, dense, n, k, stream);
}

hipError_t launch_exl3_mul24_recon_super64(const uint16_t* trellis, uint32_t bits, int8_t* dense,
                                          uint32_t n, uint32_t k, hipStream_t stream) {
    if ((n % 16u) != 0u || (k % 512u) != 0u || bits < 1u || bits > 8u)
        return launch_recon<2>(trellis, bits, dense, n, k, stream);
    const dim3 grid(k / 512u, n / 16u);
    const uint32_t* t32 = reinterpret_cast<const uint32_t*>(trellis);
    switch (bits) {
        case 1: exl3_mul24_recon_x4_kernel<1><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 2: exl3_mul24_recon_x4_kernel<2><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 3: exl3_mul24_recon_x4_kernel<3><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 4: exl3_mul24_recon_x4_kernel<4><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 5: exl3_mul24_recon_x4_kernel<5><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 6: exl3_mul24_recon_x4_kernel<6><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 7: exl3_mul24_recon_x4_kernel<7><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        case 8: exl3_mul24_recon_x4_kernel<8><<<grid, 256, 0, stream>>>(t32, dense, k); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

hipError_t launch_exl3_mul24_recon_wmma(const uint16_t* trellis, uint32_t bits, int8_t* dense, uint32_t n, uint32_t k,
                                        hipStream_t stream, bool input_k_major) {
    if (input_k_major) {
        if ((n % 16u) || (k % 128u)) return hipErrorInvalidValue;
        const dim3 grid(k / 128u, n / 16u);
        auto words = reinterpret_cast<const uint32_t *>(trellis);
        if (bits == 3)
            exl3_mul24_recon_kernel<3, 1, true><<<grid, 256, 0, stream>>>(words, dense, k);
        else if (bits == 4)
            exl3_mul24_recon_kernel<4, 1, true><<<grid, 256, 0, stream>>>(words, dense, k);
        else if (bits == 5)
            exl3_mul24_recon_kernel<5, 1, true><<<grid, 256, 0, stream>>>(words, dense, k);
        else if (bits == 6)
            exl3_mul24_recon_kernel<6, 1, true><<<grid, 256, 0, stream>>>(words, dense, k);
        else
            return hipErrorInvalidValue;
        return hipGetLastError();
    }
    return launch_recon<1>(trellis, bits, dense, n, k, stream);
}

}  // namespace shelf::kernel
