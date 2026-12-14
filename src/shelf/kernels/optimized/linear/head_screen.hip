#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h>
#endif

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#if !defined(SHELF_GPU_MCU_HSACO)
#include <mutex>
#include <vector>
#endif

namespace shelf::kernel {
namespace {

using namespace exl3_detail::mul24;

#if defined(__gfx1200__) || defined(__gfx1201__)
#define SHELF_HEAD_SCREEN_GFX12 1
#else
#define SHELF_HEAD_SCREEN_GFX12 0
#endif

constexpr std::size_t kScratchAlign = 256u;

__host__ __device__ inline std::size_t align_up_256(std::size_t v) noexcept {
    return (v + kScratchAlign - 1u) & ~(kScratchAlign - 1u);
}

struct ScratchOffsets {
    std::size_t xh;
    std::size_t gscale;
    std::size_t gbias;
    std::size_t bmax;
    std::size_t list;
    std::size_t unique_blocks;
    std::size_t row_masks;
    std::size_t unique_count;
    std::size_t total;
};

__host__ __device__ inline ScratchOffsets compute_scratch_offsets(uint32_t rows, uint32_t vocab, uint32_t hidden, uint32_t hot) noexcept {
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t eff_hot = hot > nb ? nb : hot;
    const std::size_t max_picks = static_cast<std::size_t>(rows) * eff_hot;
    const std::size_t max_unique = max_picks < static_cast<std::size_t>(nb) ? max_picks : static_cast<std::size_t>(nb);
    const bool use_wmma = rows > 4u;
    ScratchOffsets o{};
    std::size_t cur = 0u;
    o.xh = cur;
    if (!use_wmma) {
        cur = align_up_256(cur + static_cast<std::size_t>(rows) * hidden * sizeof(uint16_t));
    }
    o.gscale = cur;
    if (!use_wmma) {
        cur = align_up_256(cur + static_cast<std::size_t>(rows) * groups * sizeof(float));
    }
    o.gbias = cur;
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * groups * sizeof(float));
    if (eff_hot == 0u) {
        o.total = cur;
        return o;
    }
    o.bmax = cur;
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * nb * sizeof(float));
    o.list = cur;
    cur = align_up_256(cur + max_picks * sizeof(int32_t));
    o.unique_blocks = cur;
    cur = align_up_256(cur + max_unique * sizeof(int32_t));
    o.row_masks = cur;
    cur = align_up_256(cur + max_unique * sizeof(uint64_t));
    o.unique_count = cur;
    cur = align_up_256(cur + sizeof(uint32_t));
    o.total = cur;
    return o;
}

__device__ __forceinline__ void lds_sync() {
#if SHELF_HEAD_SCREEN_GFX12
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ uint32_t decode_exl3_q_u8(uint32_t state) {
    const uint32_t prod = __umul24(state, 0xDCD12Du);
#if SHELF_HEAD_SCREEN_GFX12
    return __builtin_amdgcn_udot4(prod, 0x01010101u, 3u, false) >> 2u;
#else
    const uint32_t b = (prod & 0xffu) + ((prod >> 8u) & 0xffu) +
                       ((prod >> 16u) & 0xffu) + (prod >> 24u) + 3u;
    return b >> 2u;
#endif
}

__global__ void __launch_bounds__(128) build_head_screen_kernel(
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ svh,
    uint4* __restrict__ codes,
    uint16_t* __restrict__ scales,
    uint32_t vocab,
    uint32_t hidden) {
    __shared__ int16_t w_rot[128][128];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t b = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t k_tiles = hidden >> 4u;

    const uint32_t base_bit = (lane * 48u + 6u + 1536u - 16u) % 1536u;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % 48u;
    const uint32_t i2 = (i0 + 2u) % 48u;
    const uint32_t col_in_tile = lane & 15u;
    const uint32_t k_half = (lane >> 4u) << 3u;

    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const uint32_t kt = g * 8u + ks;
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t nt_local = wave + p * 4u;
            const uint32_t nt = b * 8u + nt_local;
            const uint32_t* tile = trellis + (static_cast<size_t>(nt) * k_tiles + kt) * 48u;
            const uint32_t w0 = tile[i0];
            const uint32_t w1 = tile[i1];
            const uint32_t w2 = tile[i2];
            const uint32_t n_local = nt_local * 16u + col_in_tile;
            const uint32_t k_base = ks * 16u + k_half;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t pos = off + i * 6u;
                const uint32_t e = pos + 16u;
                const uint32_t wl = (e - 1u) >> 5u;
                const uint32_t r = 32u - (e - 32u * wl);
                const uint32_t lo = wl == 0u ? w0 : (wl == 1u ? w1 : w2);
                const uint32_t hi = wl == 0u ? 0u : (wl == 1u ? w0 : w1);
                const uint32_t state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
                const int q = static_cast<int>(decode_exl3_q_u8(state)) - 128;
                w_rot[k_base + i][n_local] = static_cast<int16_t>(q);
            }
        }
    }
    lds_sync();

    for (uint32_t kl = wave; kl < 128u; kl += 4u) {
        const uint32_t n4 = lane * 4u;
        float v0 = static_cast<float>(w_rot[kl][n4 + 0u]);
        float v1 = static_cast<float>(w_rot[kl][n4 + 1u]);
        float v2 = static_cast<float>(w_rot[kl][n4 + 2u]);
        float v3 = static_cast<float>(w_rot[kl][n4 + 3u]);
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        w_rot[kl][n4 + 0u] = static_cast<int16_t>(static_cast<int>(v0));
        w_rot[kl][n4 + 1u] = static_cast<int16_t>(static_cast<int>(v1));
        w_rot[kl][n4 + 2u] = static_cast<int16_t>(static_cast<int>(v2));
        w_rot[kl][n4 + 3u] = static_cast<int16_t>(static_cast<int>(v3));
    }
    lds_sync();

    const uint32_t j = b * 128u + tid;
    const float col_factor = f16_bits_to_f32(svh[j]) *
        (kInvSqrt128 * ::shelf::quantization::exl3::kExl3Int8GridStep);
    if (col_factor == 0.0f || !isfinite(col_factor)) {
        scales[static_cast<size_t>(g) * vocab + j] = 0u;
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        codes[static_cast<size_t>(3u * g + 0u) * vocab + j] = zero;
        codes[static_cast<size_t>(3u * g + 1u) * vocab + j] = zero;
        codes[static_cast<size_t>(3u * g + 2u) * vocab + j] = zero;
        return;
    }

    const float sign = col_factor < 0.0f ? -1.0f : 1.0f;
    const float mag = fabsf(col_factor);
    float ss = 0.0f;
    for (uint32_t i = 0u; i < 128u; ++i) {
        const float v = static_cast<float>(w_rot[i][tid]);
        ss += v * v;
    }

    constexpr float kInitScale = 0.5860f;
    constexpr float kHalfLevel = 3.5f;
    constexpr float kMaxLevel = 7.0f;

    float s = kInitScale * sqrtf(ss * (1.0f / 128.0f));
    for (int it = 0; it < 4 && s > 0.0f; ++it) {
        const float inv = 1.0f / s;
        float num = 0.0f;
        float den = 0.0f;
        for (uint32_t i = 0u; i < 128u; ++i) {
            const float v = sign * static_cast<float>(w_rot[i][tid]);
            const float l = fminf(fmaxf(rintf(v * inv + kHalfLevel), 0.0f), kMaxLevel) - kHalfLevel;
            num += v * l;
            den += l * l;
        }
        if (!(num > 0.0f) || !(den > 0.0f)) break;
        s = num / den;
    }

    const __half sh = __float2half_rn(fminf(s * mag, 65504.0f));
    const float sq = __half2float(sh);
    scales[static_cast<size_t>(g) * vocab + j] = __half_as_ushort(sh);
    const float inv = sq > 0.0f ? (mag / sq) : 0.0f;

    uint32_t hi_word[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        uint32_t word[4] = {0u, 0u, 0u, 0u};
        for (uint32_t i = 0u; i < 64u; ++i) {
            const float v = sign * static_cast<float>(w_rot[h * 64u + i][tid]);
            const uint32_t c = static_cast<uint32_t>(fminf(fmaxf(rintf(v * inv + 3.5f), 0.0f), 7.0f));
            const uint32_t q = i >> 4u;
            const uint32_t r = i & 15u;
            const uint32_t p = r >> 1u;
            const uint32_t odd = r & 1u;
            word[q] |= (c & 3u) << (2u * p + 16u * odd);
            hi_word[h * 2u + (q >> 1u)] |= (c >> 2u) << (p + ((q & 1u) ? 8u : 0u) + 16u * odd);
        }
        codes[static_cast<size_t>(3u * g + h) * vocab + j] =
            make_uint4(word[0], word[1], word[2], word[3]);
    }
    codes[static_cast<size_t>(3u * g + 2u) * vocab + j] =
        make_uint4(hi_word[0], hi_word[1], hi_word[2], hi_word[3]);
}

__global__ void __launch_bounds__(128) build_head_screen_bit2_kernel(
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ svh,
    uint4* __restrict__ codes,
    uint16_t* __restrict__ scales,
    uint32_t vocab,
    uint32_t hidden) {
    __shared__ int16_t w_rot[128][128];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t b = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t k_tiles = hidden >> 4u;

    const uint32_t base_bit = (lane * 48u + 6u + 1536u - 16u) % 1536u;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % 48u;
    const uint32_t i2 = (i0 + 2u) % 48u;
    const uint32_t col_in_tile = lane & 15u;
    const uint32_t k_half = (lane >> 4u) << 3u;

    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const uint32_t kt = g * 8u + ks;
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t nt_local = wave + p * 4u;
            const uint32_t nt = b * 8u + nt_local;
            const uint32_t* tile = trellis + (static_cast<size_t>(nt) * k_tiles + kt) * 48u;
            const uint32_t w0 = tile[i0];
            const uint32_t w1 = tile[i1];
            const uint32_t w2 = tile[i2];
            const uint32_t n_local = nt_local * 16u + col_in_tile;
            const uint32_t k_base = ks * 16u + k_half;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t pos = off + i * 6u;
                const uint32_t e = pos + 16u;
                const uint32_t wl = (e - 1u) >> 5u;
                const uint32_t r = 32u - (e - 32u * wl);
                const uint32_t lo = wl == 0u ? w0 : (wl == 1u ? w1 : w2);
                const uint32_t hi = wl == 0u ? 0u : (wl == 1u ? w0 : w1);
                const uint32_t state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
                const int q = static_cast<int>(decode_exl3_q_u8(state)) - 128;
                w_rot[k_base + i][n_local] = static_cast<int16_t>(q);
            }
        }
    }
    lds_sync();

    for (uint32_t kl = wave; kl < 128u; kl += 4u) {
        const uint32_t n4 = lane * 4u;
        float v0 = static_cast<float>(w_rot[kl][n4 + 0u]);
        float v1 = static_cast<float>(w_rot[kl][n4 + 1u]);
        float v2 = static_cast<float>(w_rot[kl][n4 + 2u]);
        float v3 = static_cast<float>(w_rot[kl][n4 + 3u]);
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        w_rot[kl][n4 + 0u] = static_cast<int16_t>(static_cast<int>(v0));
        w_rot[kl][n4 + 1u] = static_cast<int16_t>(static_cast<int>(v1));
        w_rot[kl][n4 + 2u] = static_cast<int16_t>(static_cast<int>(v2));
        w_rot[kl][n4 + 3u] = static_cast<int16_t>(static_cast<int>(v3));
    }
    lds_sync();

    const uint32_t j = b * 128u + tid;
    const float col_factor = f16_bits_to_f32(svh[j]) *
        (kInvSqrt128 * ::shelf::quantization::exl3::kExl3Int8GridStep);
    if (col_factor == 0.0f || !isfinite(col_factor)) {
        scales[static_cast<size_t>(g) * vocab + j] = 0u;
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        codes[static_cast<size_t>(2u * g + 0u) * vocab + j] = zero;
        codes[static_cast<size_t>(2u * g + 1u) * vocab + j] = zero;
        return;
    }

    const float sign = col_factor < 0.0f ? -1.0f : 1.0f;
    const float mag = fabsf(col_factor);
    float ss = 0.0f;
    for (uint32_t i = 0u; i < 128u; ++i) {
        const float v = static_cast<float>(w_rot[i][tid]);
        ss += v * v;
    }

    constexpr float kInitScale = 0.9957f;
    constexpr float kHalfLevel = 1.5f;
    constexpr float kMaxLevel = 3.0f;

    float s = kInitScale * sqrtf(ss * (1.0f / 128.0f));
    for (int it = 0; it < 4 && s > 0.0f; ++it) {
        const float inv = 1.0f / s;
        float num = 0.0f;
        float den = 0.0f;
        for (uint32_t i = 0u; i < 128u; ++i) {
            const float v = sign * static_cast<float>(w_rot[i][tid]);
            const float l = fminf(fmaxf(rintf(v * inv + kHalfLevel), 0.0f), kMaxLevel) - kHalfLevel;
            num += v * l;
            den += l * l;
        }
        if (!(num > 0.0f) || !(den > 0.0f)) break;
        s = num / den;
    }

    const __half sh = __float2half_rn(fminf(s * mag, 65504.0f));
    const float sq = __half2float(sh);
    scales[static_cast<size_t>(g) * vocab + j] = __half_as_ushort(sh);
    const float inv = sq > 0.0f ? (mag / sq) : 0.0f;

#pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        uint32_t word[4] = {0u, 0u, 0u, 0u};
        for (uint32_t i = 0u; i < 64u; ++i) {
            const float v = sign * static_cast<float>(w_rot[h * 64u + i][tid]);
            const uint32_t c = static_cast<uint32_t>(fminf(fmaxf(rintf(v * inv + 1.5f), 0.0f), 3.0f));
            const uint32_t q = i >> 4u;
            const uint32_t r = i & 15u;
            const uint32_t p = r >> 1u;
            const uint32_t odd = r & 1u;
            word[q] |= (c & 3u) << (2u * p + 16u * odd);
        }
        codes[static_cast<size_t>(2u * g + h) * vocab + j] =
            make_uint4(word[0], word[1], word[2], word[3]);
    }
}

__global__ void __launch_bounds__(128) head_screen_prep_kernel(
    const int8_t* __restrict__ activations,
    const float* __restrict__ act_scales,
    _Float16* __restrict__ xh,
    float* __restrict__ gscale,
    float* __restrict__ gbias,
    uint32_t hidden,
    uint32_t code_stride,
    uint32_t scale_stride) {
    __shared__ float wsum[4];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t r = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t groups = hidden >> 7u;
    const uint32_t col = g * 128u + tid;

    const float v = static_cast<float>(activations[static_cast<size_t>(r) * code_stride + col]) * (1.0f / 128.0f);
    xh[static_cast<size_t>(r) * hidden + col] = static_cast<_Float16>(v);

    float s = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
    if (lane == 0u) wsum[wave] = s;
    lds_sync();
    if (tid == 0u) {
        const float sum = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        gscale[static_cast<size_t>(r) * groups + g] =
            128.0f * act_scales[static_cast<size_t>(r) * scale_stride + g];
        gbias[static_cast<size_t>(r) * groups + g] = 1027.5f * sum;
    }
}

__global__ void __launch_bounds__(32) head_screen_prep_wmma_kernel(
    const int8_t* __restrict__ activations,
    float* __restrict__ gbias,
    uint32_t hidden,
    uint32_t code_stride) {
    const uint32_t lane = threadIdx.x;
    const uint32_t r = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t groups = hidden >> 7u;
    uint32_t word;
    __builtin_memcpy(&word, activations + static_cast<size_t>(r) * code_stride + g * 128u + lane * 4u, sizeof(word));
    int32_t s = static_cast<int32_t>(static_cast<int8_t>(word & 0xffu)) +
                static_cast<int32_t>(static_cast<int8_t>((word >> 8u) & 0xffu)) +
                static_cast<int32_t>(static_cast<int8_t>((word >> 16u) & 0xffu)) +
                static_cast<int32_t>(static_cast<int8_t>((word >> 24u) & 0xffu));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
    if (lane == 0u) {
        gbias[static_cast<size_t>(r) * groups + g] = 3.5f * static_cast<float>(s);
    }
}

__global__ void __launch_bounds__(128) head_screen_prep_bit2_kernel(
    const int8_t* __restrict__ activations,
    const float* __restrict__ act_scales,
    _Float16* __restrict__ xh,
    float* __restrict__ gscale,
    float* __restrict__ gbias,
    uint32_t hidden,
    uint32_t code_stride,
    uint32_t scale_stride) {
    __shared__ float wsum[4];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t r = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t groups = hidden >> 7u;
    const uint32_t col = g * 128u + tid;

    const float v = static_cast<float>(activations[static_cast<size_t>(r) * code_stride + col]) * (1.0f / 128.0f);
    xh[static_cast<size_t>(r) * hidden + col] = static_cast<_Float16>(v);

    float s = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
    if (lane == 0u) wsum[wave] = s;
    lds_sync();
    if (tid == 0u) {
        const float sum = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        gscale[static_cast<size_t>(r) * groups + g] =
            128.0f * act_scales[static_cast<size_t>(r) * scale_stride + g];
        gbias[static_cast<size_t>(r) * groups + g] = 1025.5f * sum;
    }
}

__global__ void __launch_bounds__(32) head_screen_prep_wmma_bit2_kernel(
    const int8_t* __restrict__ activations,
    float* __restrict__ gbias,
    uint32_t hidden,
    uint32_t code_stride) {
    const uint32_t lane = threadIdx.x;
    const uint32_t r = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t groups = hidden >> 7u;
    uint32_t word;
    __builtin_memcpy(&word, activations + static_cast<size_t>(r) * code_stride + g * 128u + lane * 4u, sizeof(word));
    int32_t s = static_cast<int32_t>(static_cast<int8_t>(word & 0xffu)) +
                static_cast<int32_t>(static_cast<int8_t>((word >> 8u) & 0xffu)) +
                static_cast<int32_t>(static_cast<int8_t>((word >> 16u) & 0xffu)) +
                static_cast<int32_t>(static_cast<int8_t>((word >> 24u) & 0xffu));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
    if (lane == 0u) {
        gbias[static_cast<size_t>(r) * groups + g] = 1.5f * static_cast<float>(s);
    }
}

typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) uint32_t* cu32p;
typedef const __attribute__((address_space(4))) float* cf32p;

__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
#if SHELF_HEAD_SCREEN_GFX12
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float fdot2_pair(uint32_t hb, uint32_t xr, float acc) {
#if SHELF_HEAD_SCREEN_GFX12
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2_t, hb), __builtin_bit_cast(h2_t, xr), acc, false);
#else
    const h2_t a = __builtin_bit_cast(h2_t, hb);
    const h2_t b = __builtin_bit_cast(h2_t, xr);
    return acc + static_cast<float>(a[0]) * static_cast<float>(b[0]) +
           static_cast<float>(a[1]) * static_cast<float>(b[1]);
#endif
}

__device__ __forceinline__ uint32_t u4_lane(const uint4& v, int q) {
    return q == 0 ? v.x : (q == 1 ? v.y : (q == 2 ? v.z : v.w));
}

template <int MR>
__device__ __forceinline__ void screen_accum_group(
    const uint4 (&cur)[3],
    const _Float16* __restrict__ xh,
    const float* __restrict__ gscale,
    const float* __restrict__ gbias,
    float sw,
    uint32_t g,
    uint32_t groups,
    uint32_t rows,
    uint32_t hidden,
    float (&out)[MR]) {
    float acc[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) acc[r] = 0.0f;
    for (int h = 0; h < 2; ++h) {
        const uint4 ch = h == 0 ? cur[0] : cur[1];
        for (int q = 0; q < 4; ++q) {
            const uint32_t k0 = g * 128u + static_cast<uint32_t>(h * 64 + q * 16);
            const uint32_t wq = u4_lane(ch, q);
            uint32_t hb[8];
            const uint32_t hw = u4_lane(cur[2], h * 2 + (q >> 1));
            const uint32_t hs = (q & 1) ? ((hw >> 6u) & 0x03fc03fcu) : ((hw & 0x00ff00ffu) << 2u);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t lo =
                    ((wq >> (2u * static_cast<uint32_t>(p))) & 0x00030003u) | 0x64006400u;
                hb[p] = lo | ((hs >> static_cast<uint32_t>(p)) & 0x00040004u);
            }
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                if (static_cast<uint32_t>(r) < rows) {
#if SHELF_HEAD_SCREEN_GFX12
                    const cu32p xr = (cu32p)(xh + static_cast<size_t>(r) * hidden + k0);
#else
                    const uint32_t* xr = reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(r) * hidden + k0);
#endif
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        acc[r] = fdot2_pair(hb[p], xr[p], acc[r]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        if (static_cast<uint32_t>(r) < rows) {
            const size_t idx = static_cast<size_t>(r) * groups + g;
#if SHELF_HEAD_SCREEN_GFX12
            const float gs = (MR < 8) ? ((cf32p)gscale)[idx] : gscale[idx];
            const float gb = (MR < 8) ? ((cf32p)gbias)[idx] : gbias[idx];
#else
            const float gs = gscale[idx];
            const float gb = gbias[idx];
#endif
            out[r] += (sw * gs) * (acc[r] - gb);
        }
    }
}

template <int MR, int PF>
__device__ __forceinline__ void head_screen_fwd_body(
    const uint4* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const _Float16* __restrict__ xh,
    const float* __restrict__ gscale,
    const float* __restrict__ gbias,
    float* __restrict__ logits,
    float* __restrict__ bmax,
    uint32_t rows,
    uint32_t vocab,
    uint32_t hidden,
    uint32_t logits_stride,
    bool mask_output) {
    __shared__ float wmax[MR][4];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t j = blockIdx.x * 128u + tid;

    float out[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) out[r] = 0.0f;

    const uint4* col = codes + j;
    uint4 ring[PF][3];
#pragma unroll
    for (int p = 0; p < PF; ++p) {
        const uint32_t g = static_cast<uint32_t>(p) < groups ? static_cast<uint32_t>(p) : (groups - 1u);
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            ring[p][s] = nt_load_u4(col + static_cast<size_t>(3 * g + static_cast<uint32_t>(s)) * vocab);
        }
    }

    for (uint32_t g0 = 0u; g0 < groups; g0 += static_cast<uint32_t>(PF)) {
#pragma unroll
        for (int pp = 0; pp < PF; ++pp) {
            const uint32_t g = g0 + static_cast<uint32_t>(pp);
            uint4 cur[3];
#pragma unroll
            for (int s = 0; s < 3; ++s) cur[s] = ring[pp][s];
            const uint32_t gn = (g + static_cast<uint32_t>(PF) < groups) ? (g + static_cast<uint32_t>(PF)) : (groups - 1u);
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                ring[pp][s] = nt_load_u4(col + static_cast<size_t>(3 * gn + static_cast<uint32_t>(s)) * vocab);
            }
            const float sw = f16_bits_to_f32(scales[static_cast<size_t>(g) * vocab + j]);
            screen_accum_group<MR>(cur, xh, gscale, gbias, sw, g, groups, rows, hidden, out);
        }
    }

#pragma unroll
    for (int r = 0; r < MR; ++r) {
        if (static_cast<uint32_t>(r) < rows) {
            const float v = out[r];
            if (logits != nullptr) {
                logits[static_cast<size_t>(r) * logits_stride + j] = mask_output ? -INFINITY : v;
            }
            float m = (v == v) ? v : -INFINITY;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
            if (lane == 0u) wmax[r][wave] = m;
        }
    }
    lds_sync();
    if (bmax != nullptr && tid < rows) {
        const float m = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
        bmax[static_cast<size_t>(tid) * nb + blockIdx.x] = m;
    }
}

template <int MR, int PF>
__global__ void __launch_bounds__(128) head_screen_fwd_kernel(
    const uint4* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const _Float16* __restrict__ xh,
    const float* __restrict__ gscale,
    const float* __restrict__ gbias,
    float* __restrict__ logits,
    float* __restrict__ bmax,
    uint32_t rows,
    uint32_t vocab,
    uint32_t hidden,
    uint32_t logits_stride,
    bool mask_output) {
    head_screen_fwd_body<MR, PF>(
        codes, scales, xh, gscale, gbias, logits, bmax,
        rows, vocab, hidden, logits_stride, mask_output);
}

template <int MR>
__device__ __forceinline__ void screen_accum_group_bit2(
    const uint4 (&cur)[2],
    const _Float16* __restrict__ xh,
    const float* __restrict__ gscale,
    const float* __restrict__ gbias,
    float sw,
    uint32_t g,
    uint32_t groups,
    uint32_t rows,
    uint32_t hidden,
    float (&out)[MR]) {
    float acc[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) acc[r] = 0.0f;
    for (int h = 0; h < 2; ++h) {
        const uint4 ch = h == 0 ? cur[0] : cur[1];
        for (int q = 0; q < 4; ++q) {
            const uint32_t k0 = g * 128u + static_cast<uint32_t>(h * 64 + q * 16);
            const uint32_t wq = u4_lane(ch, q);
            uint32_t hb[8];
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                hb[p] = ((wq >> (2u * static_cast<uint32_t>(p))) & 0x00030003u) | 0x64006400u;
            }
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                if (static_cast<uint32_t>(r) < rows) {
#if SHELF_HEAD_SCREEN_GFX12
                    const cu32p xr = (cu32p)(xh + static_cast<size_t>(r) * hidden + k0);
#else
                    const uint32_t* xr = reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(r) * hidden + k0);
#endif
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        acc[r] = fdot2_pair(hb[p], xr[p], acc[r]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        if (static_cast<uint32_t>(r) < rows) {
            const size_t idx = static_cast<size_t>(r) * groups + g;
#if SHELF_HEAD_SCREEN_GFX12
            const float gs = (MR < 8) ? ((cf32p)gscale)[idx] : gscale[idx];
            const float gb = (MR < 8) ? ((cf32p)gbias)[idx] : gbias[idx];
#else
            const float gs = gscale[idx];
            const float gb = gbias[idx];
#endif
            out[r] += (sw * gs) * (acc[r] - gb);
        }
    }
}

template <int MR, int PF>
__global__ void __launch_bounds__(128) head_screen_fwd_bit2_kernel(
    const uint4* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const _Float16* __restrict__ xh,
    const float* __restrict__ gscale,
    const float* __restrict__ gbias,
    float* __restrict__ logits,
    float* __restrict__ bmax,
    uint32_t rows,
    uint32_t vocab,
    uint32_t hidden,
    uint32_t logits_stride,
    bool mask_output) {
    __shared__ float wmax[MR][4];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t j = blockIdx.x * 128u + tid;

    float out[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) out[r] = 0.0f;

    const uint4* col = codes + j;
    uint4 ring[PF][2];
#pragma unroll
    for (int p = 0; p < PF; ++p) {
        const uint32_t g = static_cast<uint32_t>(p) < groups ? static_cast<uint32_t>(p) : (groups - 1u);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            ring[p][s] = nt_load_u4(col + static_cast<size_t>(2u * g + static_cast<uint32_t>(s)) * vocab);
        }
    }

    for (uint32_t g0 = 0u; g0 < groups; g0 += static_cast<uint32_t>(PF)) {
#pragma unroll
        for (int pp = 0; pp < PF; ++pp) {
            const uint32_t g = g0 + static_cast<uint32_t>(pp);
            uint4 cur[2];
#pragma unroll
            for (int s = 0; s < 2; ++s) cur[s] = ring[pp][s];
            const uint32_t gn = (g + static_cast<uint32_t>(PF) < groups) ? (g + static_cast<uint32_t>(PF)) : (groups - 1u);
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                ring[pp][s] = nt_load_u4(col + static_cast<size_t>(2u * gn + static_cast<uint32_t>(s)) * vocab);
            }
            const float sw = f16_bits_to_f32(scales[static_cast<size_t>(g) * vocab + j]);
            screen_accum_group_bit2<MR>(cur, xh, gscale, gbias, sw, g, groups, rows, hidden, out);
        }
    }

#pragma unroll
    for (int r = 0; r < MR; ++r) {
        if (static_cast<uint32_t>(r) < rows) {
            const float v = out[r];
            if (logits != nullptr) {
                logits[static_cast<size_t>(r) * logits_stride + j] = mask_output ? -INFINITY : v;
            }
            float m = (v == v) ? v : -INFINITY;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
            if (lane == 0u) wmax[r][wave] = m;
        }
    }
    lds_sync();
    if (bmax != nullptr && tid < rows) {
        const float m = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
        bmax[static_cast<size_t>(tid) * nb + blockIdx.x] = m;
    }
}

template <int MT>
__global__ void __launch_bounds__(256) head_screen_fwd_bit2_wmma_kernel(
    const uint4* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const int8_t* __restrict__ activations,
    const float* __restrict__ act_scales,
    const float* __restrict__ gbias,
    float* __restrict__ logits,
    float* __restrict__ bmax,
    uint32_t rows,
    uint32_t vocab,
    uint32_t hidden,
    uint32_t code_stride,
    uint32_t scale_stride,
    uint32_t logits_stride,
    bool mask_output) {
    constexpr uint32_t kRowsTile = static_cast<uint32_t>(MT) * 16u;
    constexpr uint32_t kSmStride = 136u;
    __shared__ __align__(16) int8_t smem_a[kRowsTile * kSmStride];
    __shared__ float smem_gs[kRowsTile];
    __shared__ float smem_gb[kRowsTile];
    __shared__ float wmax[kRowsTile][8];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t j = blockIdx.x * 128u + wave * 16u + col;

    float out[MT][8];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) out[mt][i] = 0.0f;
    }

    const uint4* col_base = codes + j;
    uint4 cw = nt_load_u4(col_base + static_cast<size_t>(half) * vocab);

    for (uint32_t g = 0u; g < groups; ++g) {
        constexpr uint32_t kChunks = kRowsTile * 16u;
#pragma unroll
        for (uint32_t idx = tid; idx < kChunks; idx += 256u) {
            const uint32_t r = idx >> 4u;
            const uint32_t c8 = idx & 15u;
            uint64_t val = 0u;
            if (r < rows) {
                __builtin_memcpy(&val, activations + static_cast<size_t>(r) * code_stride + g * 128u + c8 * 8u, sizeof(val));
            }
            *reinterpret_cast<uint64_t*>(smem_a + r * kSmStride + c8 * 8u) = val;
        }
        if (tid < kRowsTile) {
            smem_gs[tid] = (tid < rows) ? act_scales[static_cast<size_t>(tid) * scale_stride + g] : 0.0f;
            smem_gb[tid] = (tid < rows) ? gbias[static_cast<size_t>(tid) * groups + g] : 0.0f;
        }
        lds_sync();

        uint4 nxt_cw = cw;
        if (g + 1u < groups) {
            const uint32_t gn = g + 1u;
            nxt_cw = nt_load_u4(col_base + static_cast<size_t>(2u * gn + half) * vocab);
        }
        const float sw = f16_bits_to_f32(scales[static_cast<size_t>(g) * vocab + j]);

#if SHELF_HEAD_SCREEN_GFX12
        int32x8_t acc[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) acc[mt] = int32x8_t{};

#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t wq = u4_lane(cw, q);
            const uint32_t p0 = wq & 0x00030003u;
            const uint32_t p1 = (wq >> 2u) & 0x00030003u;
            const uint32_t p2 = (wq >> 4u) & 0x00030003u;
            const uint32_t p3 = (wq >> 6u) & 0x00030003u;
            const uint32_t p4 = (wq >> 8u) & 0x00030003u;
            const uint32_t p5 = (wq >> 10u) & 0x00030003u;
            const uint32_t p6 = (wq >> 12u) & 0x00030003u;
            const uint32_t p7 = (wq >> 14u) & 0x00030003u;

            const uint32_t lo0 = __builtin_amdgcn_perm(p1, p0, 0x06040200u);
            const uint32_t lo1 = __builtin_amdgcn_perm(p3, p2, 0x06040200u);
            const uint32_t hi0 = __builtin_amdgcn_perm(p5, p4, 0x06040200u);
            const uint32_t hi1 = __builtin_amdgcn_perm(p7, p6, 0x06040200u);

            const uint32_t send0 = (half == 0u) ? hi0 : lo0;
            const uint32_t send1 = (half == 0u) ? hi1 : lo1;
            const uint32_t recv0 = __shfl_xor(send0, 16, 32);
            const uint32_t recv1 = __shfl_xor(send1, 16, 32);

            const int32x2_t bA{
                static_cast<int32_t>((half == 0u) ? lo0 : recv0),
                static_cast<int32_t>((half == 0u) ? lo1 : recv1)};
            const int32x2_t bB{
                static_cast<int32_t>((half == 0u) ? recv0 : hi0),
                static_cast<int32_t>((half == 0u) ? recv1 : hi1)};

            const uint32_t kA = static_cast<uint32_t>(q) * 16u + half * 8u;
            const uint32_t kB = 64u + kA;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t row_off = (static_cast<uint32_t>(mt) * 16u + col) * kSmStride;
                const int32x2_t aA = *reinterpret_cast<const int32x2_t*>(smem_a + row_off + kA);
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aA, true, bA, acc[mt], false);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t row_off = (static_cast<uint32_t>(mt) * 16u + col) * kSmStride;
                const int32x2_t aB = *reinterpret_cast<const int32x2_t*>(smem_a + row_off + kB);
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aB, true, bB, acc[mt], false);
            }
        }

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t r = static_cast<uint32_t>(mt) * 16u + half * 8u + static_cast<uint32_t>(i);
                if (r < rows) {
                    out[mt][i] += (sw * smem_gs[r]) * (static_cast<float>(acc[mt][i]) - smem_gb[r]);
                }
            }
        }
#else
        int32_t acc[MT][8]{};
        for (int q = 0; q < 4; ++q) {
            const uint32_t wq = u4_lane(cw, q);
            uint32_t c_val[16];
            for (int p = 0; p < 8; ++p) {
                const uint32_t pair = (wq >> (2u * static_cast<uint32_t>(p))) & 0x00030003u;
                c_val[2 * p] = pair & 3u;
                c_val[2 * p + 1] = (pair >> 16u) & 3u;
            }
            const uint32_t k_off = half * 64u + static_cast<uint32_t>(q) * 16u;
            for (int mt = 0; mt < MT; ++mt) {
                for (int i = 0; i < 8; ++i) {
                    const uint32_t r0 = static_cast<uint32_t>(mt) * 16u + static_cast<uint32_t>(i);
                    const uint32_t r1 = r0 + 8u;
                    int32_t d0 = 0;
                    int32_t d1 = 0;
                    for (int t = 0; t < 16; ++t) {
                        const int32_t w = static_cast<int32_t>(c_val[t]);
                        if (r0 < rows) d0 += static_cast<int32_t>(smem_a[r0 * kSmStride + k_off + static_cast<uint32_t>(t)]) * w;
                        if (r1 < rows) d1 += static_cast<int32_t>(smem_a[r1 * kSmStride + k_off + static_cast<uint32_t>(t)]) * w;
                    }
                    const int32_t d0_other = __shfl_xor(d0, 16, 32);
                    const int32_t d1_other = __shfl_xor(d1, 16, 32);
                    acc[mt][i] += (half == 0u) ? (d0 + d0_other) : (d1 + d1_other);
                }
            }
        }
        for (int mt = 0; mt < MT; ++mt) {
            for (int i = 0; i < 8; ++i) {
                const uint32_t r = static_cast<uint32_t>(mt) * 16u + half * 8u + static_cast<uint32_t>(i);
                if (r < rows) {
                    out[mt][i] += (sw * smem_gs[r]) * (static_cast<float>(acc[mt][i]) - smem_gb[r]);
                }
            }
        }
#endif
        cw = nxt_cw;
        if (g + 1u < groups) lds_sync();
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r = static_cast<uint32_t>(mt) * 16u + half * 8u + static_cast<uint32_t>(i);
            const float v = out[mt][i];
            if (r < rows) {
                logits[static_cast<size_t>(r) * logits_stride + j] = mask_output ? -INFINITY : v;
            }
            if (bmax != nullptr) {
                float m = (r < rows && v == v) ? v : -INFINITY;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
                if (col == 0u && r < rows) wmax[r][wave] = m;
            }
        }
    }
    if (bmax != nullptr) {
        lds_sync();
        if (tid < rows) {
            const float m0 = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
            const float m1 = fmaxf(fmaxf(wmax[tid][4], wmax[tid][5]), fmaxf(wmax[tid][6], wmax[tid][7]));
            bmax[static_cast<size_t>(tid) * nb + blockIdx.x] = fmaxf(m0, m1);
        }
    }
}

template <int MT>
__global__ void __launch_bounds__(256) head_screen_fwd_wmma_kernel(
    const uint4* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const int8_t* __restrict__ activations,
    const float* __restrict__ act_scales,
    const float* __restrict__ gbias,
    float* __restrict__ logits,
    float* __restrict__ bmax,
    uint32_t rows,
    uint32_t vocab,
    uint32_t hidden,
    uint32_t code_stride,
    uint32_t scale_stride,
    uint32_t logits_stride,
    bool mask_output) {
    constexpr uint32_t kRowsTile = static_cast<uint32_t>(MT) * 16u;
    constexpr uint32_t kSmStride = 136u;
    __shared__ __align__(16) int8_t smem_a[kRowsTile * kSmStride];
    __shared__ float smem_gs[kRowsTile];
    __shared__ float smem_gb[kRowsTile];
    __shared__ float wmax[kRowsTile][8];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t j = blockIdx.x * 128u + wave * 16u + col;

    float out[MT][8];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) out[mt][i] = 0.0f;
    }

    const uint4* col_base = codes + j;
    uint4 cw = nt_load_u4(col_base + static_cast<size_t>(half) * vocab);
    uint4 hi4 = make_uint4(0u, 0u, 0u, 0u);
    if (half == 0u) {
        hi4 = nt_load_u4(col_base + static_cast<size_t>(2u) * vocab);
    }

    for (uint32_t g = 0u; g < groups; ++g) {
        constexpr uint32_t kChunks = kRowsTile * 16u;
#pragma unroll
        for (uint32_t idx = tid; idx < kChunks; idx += 256u) {
            const uint32_t r = idx >> 4u;
            const uint32_t c8 = idx & 15u;
            uint64_t val = 0u;
            if (r < rows) {
                __builtin_memcpy(&val, activations + static_cast<size_t>(r) * code_stride + g * 128u + c8 * 8u, sizeof(val));
            }
            *reinterpret_cast<uint64_t*>(smem_a + r * kSmStride + c8 * 8u) = val;
        }
        if (tid < kRowsTile) {
            smem_gs[tid] = (tid < rows) ? act_scales[static_cast<size_t>(tid) * scale_stride + g] : 0.0f;
            smem_gb[tid] = (tid < rows) ? gbias[static_cast<size_t>(tid) * groups + g] : 0.0f;
        }
        lds_sync();

        const uint32_t hi_z = __shfl_xor(hi4.z, 16, 32);
        const uint32_t hi_w = __shfl_xor(hi4.w, 16, 32);
        const uint32_t hw0 = (half == 0u) ? hi4.x : hi_z;
        const uint32_t hw1 = (half == 0u) ? hi4.y : hi_w;

        uint4 nxt_cw = cw;
        uint4 nxt_hi4 = hi4;
        if (g + 1u < groups) {
            const uint32_t gn = g + 1u;
            nxt_cw = nt_load_u4(col_base + static_cast<size_t>(3u * gn + half) * vocab);
            if (half == 0u) {
                nxt_hi4 = nt_load_u4(col_base + static_cast<size_t>(3u * gn + 2u) * vocab);
            }
        }
        const float sw = f16_bits_to_f32(scales[static_cast<size_t>(g) * vocab + j]);

#if SHELF_HEAD_SCREEN_GFX12
        int32x8_t acc[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) acc[mt] = int32x8_t{};

#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t wq = u4_lane(cw, q);
            const uint32_t hw = (q < 2) ? hw0 : hw1;
            const uint32_t hs = (q & 1) ? ((hw >> 6u) & 0x03fc03fcu) : ((hw & 0x00ff00ffu) << 2u);

            const uint32_t p0 = (wq & 0x00030003u) | (hs & 0x00040004u);
            const uint32_t p1 = ((wq >> 2u) & 0x00030003u) | ((hs >> 1u) & 0x00040004u);
            const uint32_t p2 = ((wq >> 4u) & 0x00030003u) | ((hs >> 2u) & 0x00040004u);
            const uint32_t p3 = ((wq >> 6u) & 0x00030003u) | ((hs >> 3u) & 0x00040004u);
            const uint32_t p4 = ((wq >> 8u) & 0x00030003u) | ((hs >> 4u) & 0x00040004u);
            const uint32_t p5 = ((wq >> 10u) & 0x00030003u) | ((hs >> 5u) & 0x00040004u);
            const uint32_t p6 = ((wq >> 12u) & 0x00030003u) | ((hs >> 6u) & 0x00040004u);
            const uint32_t p7 = ((wq >> 14u) & 0x00030003u) | ((hs >> 7u) & 0x00040004u);

            const uint32_t lo0 = __builtin_amdgcn_perm(p1, p0, 0x06040200u);
            const uint32_t lo1 = __builtin_amdgcn_perm(p3, p2, 0x06040200u);
            const uint32_t hi0 = __builtin_amdgcn_perm(p5, p4, 0x06040200u);
            const uint32_t hi1 = __builtin_amdgcn_perm(p7, p6, 0x06040200u);

            const uint32_t send0 = (half == 0u) ? hi0 : lo0;
            const uint32_t send1 = (half == 0u) ? hi1 : lo1;
            const uint32_t recv0 = __shfl_xor(send0, 16, 32);
            const uint32_t recv1 = __shfl_xor(send1, 16, 32);

            const int32x2_t bA{
                static_cast<int32_t>((half == 0u) ? lo0 : recv0),
                static_cast<int32_t>((half == 0u) ? lo1 : recv1)};
            const int32x2_t bB{
                static_cast<int32_t>((half == 0u) ? recv0 : hi0),
                static_cast<int32_t>((half == 0u) ? recv1 : hi1)};

            const uint32_t kA = static_cast<uint32_t>(q) * 16u + half * 8u;
            const uint32_t kB = 64u + kA;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t row_off = (static_cast<uint32_t>(mt) * 16u + col) * kSmStride;
                const int32x2_t aA = *reinterpret_cast<const int32x2_t*>(smem_a + row_off + kA);
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aA, true, bA, acc[mt], false);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t row_off = (static_cast<uint32_t>(mt) * 16u + col) * kSmStride;
                const int32x2_t aB = *reinterpret_cast<const int32x2_t*>(smem_a + row_off + kB);
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aB, true, bB, acc[mt], false);
            }
        }

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t r = static_cast<uint32_t>(mt) * 16u + half * 8u + static_cast<uint32_t>(i);
                if (r < rows) {
                    out[mt][i] += (sw * smem_gs[r]) * (static_cast<float>(acc[mt][i]) - smem_gb[r]);
                }
            }
        }
#else
        int32_t acc[MT][8]{};
        for (int q = 0; q < 4; ++q) {
            const uint32_t wq = u4_lane(cw, q);
            const uint32_t hw = (q < 2) ? hw0 : hw1;
            const uint32_t hs = (q & 1) ? ((hw >> 6u) & 0x03fc03fcu) : ((hw & 0x00ff00ffu) << 2u);
            uint32_t c_val[16];
            for (int p = 0; p < 8; ++p) {
                const uint32_t pair = ((wq >> (2u * static_cast<uint32_t>(p))) & 0x00030003u) |
                                      ((hs >> static_cast<uint32_t>(p)) & 0x00040004u);
                c_val[2 * p] = pair & 7u;
                c_val[2 * p + 1] = (pair >> 16u) & 7u;
            }
            const uint32_t k_off = half * 64u + static_cast<uint32_t>(q) * 16u;
            for (int mt = 0; mt < MT; ++mt) {
                for (int i = 0; i < 8; ++i) {
                    const uint32_t r0 = static_cast<uint32_t>(mt) * 16u + static_cast<uint32_t>(i);
                    const uint32_t r1 = r0 + 8u;
                    int32_t d0 = 0;
                    int32_t d1 = 0;
                    for (int t = 0; t < 16; ++t) {
                        const int32_t w = static_cast<int32_t>(c_val[t]);
                        if (r0 < rows) d0 += static_cast<int32_t>(smem_a[r0 * kSmStride + k_off + static_cast<uint32_t>(t)]) * w;
                        if (r1 < rows) d1 += static_cast<int32_t>(smem_a[r1 * kSmStride + k_off + static_cast<uint32_t>(t)]) * w;
                    }
                    const int32_t d0_other = __shfl_xor(d0, 16, 32);
                    const int32_t d1_other = __shfl_xor(d1, 16, 32);
                    acc[mt][i] += (half == 0u) ? (d0 + d0_other) : (d1 + d1_other);
                }
            }
        }
        for (int mt = 0; mt < MT; ++mt) {
            for (int i = 0; i < 8; ++i) {
                const uint32_t r = static_cast<uint32_t>(mt) * 16u + half * 8u + static_cast<uint32_t>(i);
                if (r < rows) {
                    out[mt][i] += (sw * smem_gs[r]) * (static_cast<float>(acc[mt][i]) - smem_gb[r]);
                }
            }
        }
#endif
        cw = nxt_cw;
        hi4 = nxt_hi4;
        if (g + 1u < groups) lds_sync();
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r = static_cast<uint32_t>(mt) * 16u + half * 8u + static_cast<uint32_t>(i);
            const float v = out[mt][i];
            if (r < rows) {
                logits[static_cast<size_t>(r) * logits_stride + j] = mask_output ? -INFINITY : v;
            }
            if (bmax != nullptr) {
                float m = (r < rows && v == v) ? v : -INFINITY;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
                if (col == 0u && r < rows) wmax[r][wave] = m;
            }
        }
    }
    if (bmax != nullptr) {
        lds_sync();
        if (tid < rows) {
            const float m0 = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
            const float m1 = fmaxf(fmaxf(wmax[tid][4], wmax[tid][5]), fmaxf(wmax[tid][6], wmax[tid][7]));
            bmax[static_cast<size_t>(tid) * nb + blockIdx.x] = fmaxf(m0, m1);
        }
    }
}

__device__ __forceinline__ uint32_t screen_ord(float v) {
    if (!(v == v)) return 0x007fffffu;
    const uint32_t u = (v == 0.0f) ? 0u : __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void screen_shfl_swap(uint32_t& k, int& i, int mask, bool desc) {
    const uint32_t ok = __shfl_xor(k, mask, 32);
    const int oi = __shfl_xor(i, mask, 32);
    const bool me_gt = (k > ok) || (k == ok && i < oi);
    const bool hi = (threadIdx.x & mask) != 0;
    if ((desc ? !hi : hi) ? !me_gt : me_gt) {
        k = ok;
        i = oi;
    }
}

__device__ __forceinline__ void screen_sort32(uint32_t& k, int& i, bool desc) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
#pragma unroll
    for (int sz = 2; sz <= 32; sz <<= 1) {
        const bool dir = ((lane & sz) == 0) ? desc : !desc;
#pragma unroll
        for (int st = sz >> 1; st > 0; st >>= 1) screen_shfl_swap(k, i, st, dir);
    }
}

__device__ __forceinline__ void screen_pair_swap(uint32_t& ka, int& ia, uint32_t& kb, int& ib, bool desc) {
    const bool a_gt = (ka > kb) || (ka == kb && ia < ib);
    if (desc ? !a_gt : a_gt) {
        const uint32_t tk = ka;
        ka = kb;
        kb = tk;
        const int ti = ia;
        ia = ib;
        ib = ti;
    }
}

__device__ __forceinline__ void screen_sort64(uint32_t& k0, int& i0, uint32_t& k1, int& i1, bool desc) {
    screen_sort32(k0, i0, desc);
    screen_sort32(k1, i1, !desc);
    screen_pair_swap(k0, i0, k1, i1, desc);
#pragma unroll
    for (int st = 16; st > 0; st >>= 1) {
        screen_shfl_swap(k0, i0, st, desc);
        screen_shfl_swap(k1, i1, st, desc);
    }
}

__device__ __forceinline__ void screen_sort128(uint32_t (&k)[4], int (&i)[4]) {
    screen_sort64(k[0], i[0], k[1], i[1], true);
    screen_sort64(k[2], i[2], k[3], i[3], false);
    screen_pair_swap(k[0], i[0], k[2], i[2], true);
    screen_pair_swap(k[1], i[1], k[3], i[3], true);
    screen_pair_swap(k[0], i[0], k[1], i[1], true);
    screen_pair_swap(k[2], i[2], k[3], i[3], true);
#pragma unroll
    for (int st = 16; st > 0; st >>= 1) {
        screen_shfl_swap(k[0], i[0], st, true);
        screen_shfl_swap(k[1], i[1], st, true);
        screen_shfl_swap(k[2], i[2], st, true);
        screen_shfl_swap(k[3], i[3], st, true);
    }
}

__device__ __forceinline__ void head_screen_pick_body(
    const float* __restrict__ bmax,
    int32_t* __restrict__ list,
    int32_t* __restrict__ unique_blocks,
    uint64_t* __restrict__ row_masks,
    uint32_t* __restrict__ unique_count,
    int nb,
    int hot,
    bool single_row) {
    __shared__ uint32_t sm_lo[16];
    __shared__ uint32_t sm_hi[16];
    __shared__ uint16_t sm_cnt[16][16];
    __shared__ uint32_t cand_k[128];
    __shared__ int cand_i[128];
    __shared__ uint32_t sh_meta[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);

    if (nb <= hot) {
        if (tid < nb) {
            if (single_row) {
                unique_blocks[tid] = tid;
                row_masks[tid] = 1ull;
            } else {
                list[row * hot + tid] = tid;
            }
        }
        if (single_row && tid == 0) *unique_count = static_cast<uint32_t>(nb);
        return;
    }

    const float* src = bmax + static_cast<size_t>(row) * static_cast<size_t>(nb);
    const uint32_t ninf_k = 0x007fffffu;
    uint32_t kv[4];
    int iv[4];
    uint32_t lmax = 0u;
    uint32_t lmin = 0xffffffffu;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = tid + j * 512;
        iv[j] = idx;
        if (idx < nb) {
            const uint32_t k = screen_ord(src[idx]);
            kv[j] = k;
            if (k > lmax) lmax = k;
            if (k < lmin) lmin = k;
        } else {
            kv[j] = ninf_k;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmax = max(lmax, __shfl_xor(lmax, o, 32));
        lmin = min(lmin, __shfl_xor(lmin, o, 32));
    }
    if (lane == 0) {
        sm_hi[wave] = lmax;
        sm_lo[wave] = lmin;
    }
    lds_sync();
    if (wave == 0) {
        uint32_t gmax = (lane < 16) ? sm_hi[lane] : 0u;
        uint32_t gmin = (lane < 16) ? sm_lo[lane] : 0xffffffffu;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            gmax = max(gmax, __shfl_xor(gmax, o, 32));
            gmin = min(gmin, __shfl_xor(gmin, o, 32));
        }
        if (lane == 0) {
            sh_meta[0] = gmax;
            sh_meta[1] = gmin;
        }
    }
    lds_sync();

    uint32_t hi = sh_meta[0];
    uint32_t lo = sh_meta[1];
    int n_gt = 0;
    for (int iter = 0; iter < 8 && hi > lo; ++iter) {
        const uint32_t step = ((hi - lo) >> 4u) + 1u;
        uint8_t my_b[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            my_b[j] = (iv[j] < nb && kv[j] >= lo && kv[j] <= hi)
                ? static_cast<uint8_t>((hi - kv[j]) / step)
                : 255u;
        }
        uint32_t b_cnt[16];
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            b_cnt[b] = __popc(__ballot(my_b[0] == b)) + __popc(__ballot(my_b[1] == b)) +
                       __popc(__ballot(my_b[2] == b)) + __popc(__ballot(my_b[3] == b));
        }
        if (lane < 16) sm_cnt[wave][lane] = static_cast<uint16_t>(b_cnt[lane]);
        lds_sync();
        if (wave == 0) {
            int tot = 0;
            if (lane < 16) {
#pragma unroll
                for (int w = 0; w < 16; ++w) tot += sm_cnt[w][lane];
            }
            int inc = tot;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                const int p = __shfl_up(inc, o, 32);
                if (lane >= o) inc += p;
            }
            const int exc = inc - tot;
            const unsigned int ge = static_cast<unsigned int>(__ballot(lane < 16 && inc >= (hot - n_gt)));
            const int cut_b = ge ? (__ffs(ge) - 1) : 15;
            if (lane == cut_b) {
                sh_meta[2] = static_cast<uint32_t>(cut_b);
                sh_meta[3] = static_cast<uint32_t>(n_gt + exc);
                sh_meta[4] = static_cast<uint32_t>(n_gt + inc);
            }
        }
        lds_sync();
        const uint32_t cut_b = sh_meta[2];
        const uint32_t new_hi = hi - cut_b * step;
        const uint32_t new_lo = new_hi >= step ? new_hi - step + 1u : 0u;
        const uint32_t clamped_lo = (new_lo > lo) ? new_lo : lo;
        if (static_cast<int>(sh_meta[4]) <= 128) {
            lo = clamped_lo;
            break;
        }
        n_gt = static_cast<int>(sh_meta[3]);
        hi = new_hi;
        lo = clamped_lo;
    }

    const uint32_t cut_k = lo;
    const uint32_t lmask = (1u << lane) - 1u;
    uint32_t gt_mask[4], eq_mask[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        gt_mask[j] = static_cast<uint32_t>(__ballot(iv[j] < nb && kv[j] > cut_k));
        eq_mask[j] = static_cast<uint32_t>(__ballot(iv[j] < nb && kv[j] == cut_k));
    }
    if (lane == 0) {
        sm_hi[wave] = static_cast<uint32_t>(
            __popc(gt_mask[0]) + __popc(gt_mask[1]) + __popc(gt_mask[2]) + __popc(gt_mask[3]));
    }
    lds_sync();
    if (wave == 0) {
        const int c = (lane < 16) ? static_cast<int>(sm_hi[lane]) : 0;
        int inc = c;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const int p = __shfl_up(inc, o, 32);
            if (lane >= o) inc += p;
        }
        if (lane < 16) sm_lo[lane] = static_cast<uint32_t>(inc - c);
        if (lane == 15) sh_meta[5] = static_cast<uint32_t>(inc);
    }
    lds_sync();
    const int total_gt = static_cast<int>(sh_meta[5]);
    {
        int base = static_cast<int>(sm_lo[wave]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (iv[j] < nb && kv[j] > cut_k) {
                const int pos = base + __popc(gt_mask[j] & lmask);
                cand_k[pos] = kv[j];
                cand_i[pos] = iv[j];
            }
            base += __popc(gt_mask[j]);
        }
    }
    if (lane == 0) {
        sm_hi[wave] = static_cast<uint32_t>(
            __popc(eq_mask[0]) + __popc(eq_mask[1]) + __popc(eq_mask[2]) + __popc(eq_mask[3]));
    }
    lds_sync();
    if (wave == 0) {
        const int c = (lane < 16) ? static_cast<int>(sm_hi[lane]) : 0;
        int inc = c;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const int p = __shfl_up(inc, o, 32);
            if (lane >= o) inc += p;
        }
        if (lane < 16) sm_lo[lane] = static_cast<uint32_t>(inc - c);
        if (lane == 15) sh_meta[6] = static_cast<uint32_t>(inc);
    }
    lds_sync();
    const int total = total_gt + static_cast<int>(sh_meta[6]);
    int n_cand = total;
    if (total <= 128) {
        int base = total_gt + static_cast<int>(sm_lo[wave]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (iv[j] < nb && kv[j] == cut_k) {
                const int pos = base + __popc(eq_mask[j] & lmask);
                cand_k[pos] = kv[j];
                cand_i[pos] = iv[j];
            }
            base += __popc(eq_mask[j]);
        }
    } else {
        n_cand = hot;
        const int need_eq = hot - total_gt;
        int written = 0;
        for (int j = 0; j < 4 && written < need_eq; ++j) {
            if (lane == 0) sm_hi[wave] = static_cast<uint32_t>(__popc(eq_mask[j]));
            lds_sync();
            if (wave == 0) {
                const int c = (lane < 16) ? static_cast<int>(sm_hi[lane]) : 0;
                int inc = c;
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) {
                    const int p = __shfl_up(inc, o, 32);
                    if (lane >= o) inc += p;
                }
                if (lane < 16) sm_lo[lane] = static_cast<uint32_t>(inc - c);
                if (lane == 15) sh_meta[7] = static_cast<uint32_t>(inc);
            }
            lds_sync();
            if (iv[j] < nb && kv[j] == cut_k) {
                const int pos = written + static_cast<int>(sm_lo[wave]) + __popc(eq_mask[j] & lmask);
                if (pos < need_eq) {
                    cand_k[total_gt + pos] = cut_k;
                    cand_i[total_gt + pos] = iv[j];
                }
            }
            written += static_cast<int>(sh_meta[7]);
            lds_sync();
        }
    }
    lds_sync();

    auto emit = [&](int pos, int idx) {
        if (single_row) {
            unique_blocks[pos] = idx;
            row_masks[pos] = 1ull;
        } else {
            list[row * hot + pos] = idx;
        }
    };

    if (wave == 0) {
        if (n_cand <= 32 && hot <= 32) {
            uint32_t k = (lane < n_cand) ? cand_k[lane] : 0u;
            int idx = (lane < n_cand) ? cand_i[lane] : 0x7fffffff;
            screen_sort32(k, idx, true);
            if (lane < hot) emit(lane, idx);
        } else if (n_cand <= 64) {
            uint32_t k0 = (lane < n_cand) ? cand_k[lane] : 0u;
            int i0 = (lane < n_cand) ? cand_i[lane] : 0x7fffffff;
            uint32_t k1 = (lane + 32 < n_cand) ? cand_k[lane + 32] : 0u;
            int i1 = (lane + 32 < n_cand) ? cand_i[lane + 32] : 0x7fffffff;
            screen_sort64(k0, i0, k1, i1, true);
            if (lane < hot) emit(lane, i0);
            if (lane + 32 < hot) emit(lane + 32, i1);
        } else {
            uint32_t k[4];
            int idx[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = lane + j * 32;
                k[j] = (p < n_cand) ? cand_k[p] : 0u;
                idx[j] = (p < n_cand) ? cand_i[p] : 0x7fffffff;
            }
            screen_sort128(k, idx);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pos = lane + j * 32;
                if (pos < hot) emit(pos, idx[j]);
            }
        }
        if (single_row && lane == 0) {
            *unique_count = static_cast<uint32_t>(hot);
        }
    }
}

__global__ void __launch_bounds__(512) head_screen_pick_kernel(
    const float* __restrict__ bmax,
    int32_t* __restrict__ list,
    int32_t* __restrict__ unique_blocks,
    uint64_t* __restrict__ row_masks,
    uint32_t* __restrict__ unique_count,
    int nb,
    int hot,
    bool single_row) {
    head_screen_pick_body(bmax, list, unique_blocks, row_masks, unique_count,
                          nb, hot, single_row);
}

__device__ __forceinline__ void head_screen_dedup_body(
    const int32_t* __restrict__ list,
    int32_t* __restrict__ unique_blocks,
    uint64_t* __restrict__ row_masks,
    uint32_t* __restrict__ unique_count,
    uint32_t rows,
    uint32_t nb,
    uint32_t hot) {
    __shared__ uint32_t seen_lo[kHeadScreenMaxBlocks];
    __shared__ uint32_t seen_hi[kHeadScreenMaxBlocks];
    __shared__ uint32_t wave_totals[8];
    __shared__ uint32_t wave_bases[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    for (uint32_t i = tid; i < nb; i += 256u) {
        seen_lo[i] = 0u;
        seen_hi[i] = 0u;
    }
    lds_sync();

    const uint32_t total_picks = rows * hot;
    for (uint32_t i = tid; i < total_picks; i += 256u) {
        const int32_t blk = list[i];
        if (blk >= 0 && static_cast<uint32_t>(blk) < nb) {
            const uint32_t r = i / hot;
            if (r < 32u) {
                atomicOr(&seen_lo[blk], 1u << r);
            } else {
                atomicOr(&seen_hi[blk], 1u << (r - 32u));
            }
        }
    }
    lds_sync();

    uint32_t my_cnt = 0u;
    const uint32_t base_blk = tid * 8u;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t b = base_blk + k;
        if (b < nb && (seen_lo[b] != 0u || seen_hi[b] != 0u)) ++my_cnt;
    }

    uint32_t inc = my_cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t p = __shfl_up(inc, o, 32);
        if (lane >= static_cast<uint32_t>(o)) inc += p;
    }
    const uint32_t lane_exc = inc - my_cnt;
    if (lane == 31u) wave_totals[wave] = inc;
    lds_sync();

    if (wave == 0u) {
        const uint32_t wt = lane < 8u ? wave_totals[lane] : 0u;
        uint32_t winc = wt;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const uint32_t p = __shfl_up(winc, o, 32);
            if (lane >= static_cast<uint32_t>(o)) winc += p;
        }
        if (lane < 8u) wave_bases[lane] = winc - wt;
        if (lane == 7u) *unique_count = winc;
    }
    lds_sync();

    uint32_t out_pos = wave_bases[wave] + lane_exc;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t b = base_blk + k;
        if (b < nb) {
            const uint64_t mask = static_cast<uint64_t>(seen_lo[b]) |
                                  (static_cast<uint64_t>(seen_hi[b]) << 32u);
            if (mask != 0ull) {
                unique_blocks[out_pos] = static_cast<int32_t>(b);
                row_masks[out_pos] = mask;
                ++out_pos;
            }
        }
    }
}

__global__ void __launch_bounds__(256) head_screen_dedup_kernel(
    const int32_t* __restrict__ list,
    int32_t* __restrict__ unique_blocks,
    uint64_t* __restrict__ row_masks,
    uint32_t* __restrict__ unique_count,
    uint32_t rows,
    uint32_t nb,
    uint32_t hot) {
    head_screen_dedup_body(list, unique_blocks, row_masks, unique_count, rows, nb, hot);
}

template <bool kArgmaxOnly, bool kEmitSecond = false, bool kFullVocab = false>
__device__ __forceinline__ void head_screen_refine_body(
    const int8_t* __restrict__ codes,
    const float* __restrict__ act_scales,
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ svh,
    const int32_t* __restrict__ unique_blocks,
    const uint64_t* __restrict__ row_masks,
    const uint32_t* __restrict__ unique_count,
    float* __restrict__ logits,
    float* __restrict__ refine_max_val,
    int32_t* __restrict__ refine_max_id,
    uint32_t max_unique,
    uint32_t rows,
    uint32_t hidden,
    uint32_t code_stride,
    uint32_t scale_stride,
    uint32_t logits_stride) {
    if constexpr (kArgmaxOnly) {
        if (threadIdx.x < rows && blockIdx.x < max_unique) {
            refine_max_val[static_cast<size_t>(threadIdx.x) * max_unique + blockIdx.x] = -INFINITY;
            refine_max_id[static_cast<size_t>(threadIdx.x) * max_unique + blockIdx.x] = INT32_MAX;
        }
    }
    if (!kFullVocab && blockIdx.x >= *unique_count) return;
    const uint64_t rmask = kFullVocab ? ((1ull << rows) - 1ull) : row_masks[blockIdx.x];
    if (rmask == 0ull) return;
    const uint32_t blk = kFullVocab ? blockIdx.x : static_cast<uint32_t>(unique_blocks[blockIdx.x]);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t nt = blk * 8u + wave;
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t groups = hidden >> 7u;

    __shared__ __align__(16) float epi[16u * 128u];
    __shared__ uint8_t active_rows[kHeadScreenMaxRows];
    __shared__ uint32_t sh_n_active;

    if (tid < 32u) {
        const uint32_t lo_mask = static_cast<uint32_t>(rmask);
        const uint32_t hi_mask = static_cast<uint32_t>(rmask >> 32u);
        const uint32_t lo_cnt = __popc(lo_mask);
        const uint32_t lmask = (1u << tid) - 1u;
        if (((lo_mask >> tid) & 1u) != 0u) {
            active_rows[__popc(lo_mask & lmask)] = static_cast<uint8_t>(tid);
        }
        if (((hi_mask >> tid) & 1u) != 0u) {
            active_rows[lo_cnt + __popc(hi_mask & lmask)] = static_cast<uint8_t>(tid + 32u);
        }
        if (tid == 0u) {
            sh_n_active = lo_cnt + __popc(hi_mask);
        }
    }
    lds_sync();
    const uint32_t n_active = sh_n_active;

    constexpr uint32_t kWords = 48u;
#if !SHELF_HEAD_SCREEN_GFX12
    constexpr uint32_t kBits = 1536u;
    const uint32_t base_bit = (lane * 48u + 6u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;
#endif
    const uint32_t* tile_base = trellis + static_cast<size_t>(nt) * (hidden >> 4u) * kWords;

    for (uint32_t base = 0u; base < n_active; base += 16u) {
        const uint32_t tile_rows = (n_active - base) < 16u ? (n_active - base) : 16u;

#if SHELF_HEAD_SCREEN_GFX12
        const bool arow_ok = col < tile_rows;
        const uint32_t arow_idx = arow_ok ? static_cast<uint32_t>(active_rows[base + col]) : 0u;
        const int8_t* arow = codes + static_cast<size_t>(arow_idx) * code_stride + half * 8u;

        float accf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) accf[i] = 0.0f;

        const uint32_t* wp_fast = tile_base + lane;
        uint32_t cur[12];
        uint32_t nxt[12];
#pragma unroll
        for (uint32_t w_i = 0u; w_i < 12u; ++w_i) cur[w_i] = wp_fast[w_i * 32u];

        for (uint32_t g = 0u; g < groups; ++g) {
            if (g + 1u < groups) {
#pragma unroll
                for (uint32_t w_i = 0u; w_i < 12u; ++w_i) nxt[w_i] = wp_fast[384u + w_i * 32u];
            }
            int32x2_t afrag[8];
#pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                afrag[s] = int32x2_t{};
                if (arow_ok) {
                    __builtin_memcpy(&afrag[s], arow + g * 128u + s * 16u, sizeof(afrag[s]));
                }
            }
            int32x8_t acc{};
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[0], true, fast_decode_tile_rate12<false, true>(cur[0], cur[1], lane), acc, false);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[1], true, fast_decode_tile_rate12<true, true>(cur[1], cur[2], lane), acc, false);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[2], true, fast_decode_tile_rate12<false, true>(cur[3], cur[4], lane), acc, false);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[3], true, fast_decode_tile_rate12<true, true>(cur[4], cur[5], lane), acc, false);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[4], true, fast_decode_tile_rate12<false, true>(cur[6], cur[7], lane), acc, false);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[5], true, fast_decode_tile_rate12<true, true>(cur[7], cur[8], lane), acc, false);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[6], true, fast_decode_tile_rate12<false, true>(cur[9], cur[10], lane), acc, false);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[7], true, fast_decode_tile_rate12<true, true>(cur[10], cur[11], lane), acc, false);
            if (g + 1u < groups) {
#pragma unroll
                for (uint32_t w_i = 0u; w_i < 12u; ++w_i) cur[w_i] = nxt[w_i];
            }
            wp_fast += 384u;

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t lm = half * 8u + static_cast<uint32_t>(i);
                if (lm < tile_rows) {
                    const uint32_t r = static_cast<uint32_t>(active_rows[base + lm]);
                    const float sa = r < rows ? act_scales[static_cast<size_t>(r) * scale_stride + g] : 0.0f;
                    accf[i] += static_cast<float>(acc[i]) * sa;
                }
            }
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t lm = half * 8u + static_cast<uint32_t>(i);
            if (lm < tile_rows) {
                epi[lm * 128u + wave * 16u + col] =
                    accf[i] * ::shelf::quantization::exl3::kExl3Int8GridStep;
            }
        }
#else
        const uint32_t k_half = half * 8u;
        float accf[16];
#pragma unroll
        for (uint32_t lm = 0u; lm < 16u; ++lm) accf[lm] = 0.0f;
        for (uint32_t g = 0u; g < groups; ++g) {
            int32_t acc[16]{};
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t* tile = tile_base + (g * 8u + s) * kWords;
                const uint32_t w0 = tile[i0];
                const uint32_t w1 = tile[i1];
                const uint32_t w2 = tile[i2];
                int8_t wq[8];
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t pos = off + i * 6u;
                    const uint32_t e = pos + 16u;
                    const uint32_t wl = (e - 1u) >> 5u;
                    const uint32_t r = 32u - (e - 32u * wl);
                    const uint32_t lo = wl == 0u ? w0 : (wl == 1u ? w1 : w2);
                    const uint32_t hi = wl == 0u ? 0u : (wl == 1u ? w0 : w1);
                    const uint32_t state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
                    wq[i] = static_cast<int8_t>(static_cast<int>(decode_exl3_q_u8(state)) - 128);
                }
                for (uint32_t lm = 0u; lm < tile_rows; ++lm) {
                    const uint32_t r = static_cast<uint32_t>(active_rows[base + lm]);
                    const int8_t* xr = codes + static_cast<size_t>(r) * code_stride + g * 128u + s * 16u + k_half;
                    int32_t dot = 0;
                    for (uint32_t i = 0u; i < 8u; ++i) dot += static_cast<int32_t>(xr[i]) * static_cast<int32_t>(wq[i]);
                    acc[lm] += dot;
                }
            }
            for (uint32_t lm = 0u; lm < tile_rows; ++lm) {
                const uint32_t r = static_cast<uint32_t>(active_rows[base + lm]);
                const int32_t total = acc[lm] + __shfl_xor(acc[lm], 16, 32);
                if (half == 0u && r < rows) {
                    accf[lm] += static_cast<float>(total) * act_scales[static_cast<size_t>(r) * scale_stride + g];
                }
            }
        }
        if (half == 0u) {
            for (uint32_t lm = 0u; lm < tile_rows; ++lm) {
                epi[lm * 128u + wave * 16u + col] =
                    accf[lm] * ::shelf::quantization::exl3::kExl3Int8GridStep;
            }
        }
#endif

        lds_sync();

        for (uint32_t lm = wave; lm < tile_rows; lm += 8u) {
            const uint32_t r = static_cast<uint32_t>(active_rows[base + lm]);
            const uint32_t local_col = lane * 4u;
            const uint32_t out_col = blk * 128u + local_col;
            const float4 v = *reinterpret_cast<const float4*>(epi + lm * 128u + local_col);
            float v0 = v.x;
            float v1 = v.y;
            float v2 = v.z;
            float v3 = v.w;
            exl3_detail::fwht128(v0, v1, v2, v3, lane);
            v0 = (v0 * kInvSqrt128) * f16_bits_to_f32(svh[out_col + 0u]);
            v1 = (v1 * kInvSqrt128) * f16_bits_to_f32(svh[out_col + 1u]);
            v2 = (v2 * kInvSqrt128) * f16_bits_to_f32(svh[out_col + 2u]);
            v3 = (v3 * kInvSqrt128) * f16_bits_to_f32(svh[out_col + 3u]);
            if constexpr (kArgmaxOnly) {
                float bv = v0;
                float bv2 = -INFINITY;
                int32_t bi = static_cast<int32_t>(out_col + 0u);
                auto upd = [&](float val, int32_t id) {
                    if (val > bv) {
                        bv2 = bv;
                        bv = val;
                        bi = id;
                    } else if constexpr (kEmitSecond) {
                        if (val > bv2) bv2 = val;
                    }
                };
                upd(v1, static_cast<int32_t>(out_col + 1u));
                upd(v2, static_cast<int32_t>(out_col + 2u));
                upd(v3, static_cast<int32_t>(out_col + 3u));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor(bv, o, 32);
                    const int32_t oi = __shfl_xor(bi, o, 32);
                    if constexpr (kEmitSecond) {
                        const float ov2 = __shfl_xor(bv2, o, 32);
                        if (ov > bv || (ov == bv && oi < bi)) {
                            bv2 = fmaxf(bv, ov2);
                            bv = ov;
                            bi = oi;
                        } else if (ov > bv2) {
                            bv2 = ov;
                        }
                    } else {
                        if (ov > bv || (ov == bv && oi < bi)) {
                            bv = ov;
                            bi = oi;
                        }
                    }
                }
                if (lane == 0u && blockIdx.x < max_unique) {
                    refine_max_val[static_cast<size_t>(r) * max_unique + blockIdx.x] = bv;
                    refine_max_id[static_cast<size_t>(r) * max_unique + blockIdx.x] = bi;
                    if constexpr (kEmitSecond) {
                        if (rows == 1u && r == 0u) {
                            refine_max_val[static_cast<size_t>(max_unique) + blockIdx.x] = bv2;
                        }
                    }
                }
            } else {
                float* dst = logits + static_cast<size_t>(r) * logits_stride + out_col;
                if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                    *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
                } else {
                    dst[0] = v0;
                    dst[1] = v1;
                    dst[2] = v2;
                    dst[3] = v3;
                }
            }
        }
        if (base + 16u < n_active) lds_sync();
    }
}

__global__ void __launch_bounds__(256) head_screen_refine_kernel(
    const int8_t* __restrict__ codes,
    const float* __restrict__ act_scales,
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ svh,
    const int32_t* __restrict__ unique_blocks,
    const uint64_t* __restrict__ row_masks,
    const uint32_t* __restrict__ unique_count,
    float* __restrict__ logits,
    uint32_t rows,
    uint32_t hidden,
    uint32_t code_stride,
    uint32_t scale_stride,
    uint32_t logits_stride) {
    head_screen_refine_body<false>(
        codes, act_scales, trellis, svh, unique_blocks, row_masks, unique_count,
        logits, nullptr, nullptr, 0u, rows, hidden, code_stride, scale_stride, logits_stride);
}

hipError_t launch_screen_fwd_wmma(
    const uint4* codes,
    const uint16_t* scales,
    const int8_t* activations,
    const float* act_scales,
    const float* gbias,
    float* logits,
    float* bmax,
    uint32_t rows,
    uint32_t vocab,
    uint32_t hidden,
    uint32_t code_stride,
    uint32_t scale_stride,
    uint32_t logits_stride,
    bool mask_output,
    hipStream_t stream) {
    const uint32_t nb = vocab >> 7u;
    if (rows <= 16u) {
        head_screen_fwd_wmma_kernel<1><<<nb, 256, 0, stream>>>(
            codes, scales, activations, act_scales, gbias, logits, bmax,
            rows, vocab, hidden, code_stride, scale_stride, logits_stride, mask_output);
    } else if (rows <= 32u) {
        head_screen_fwd_wmma_kernel<2><<<nb, 256, 0, stream>>>(
            codes, scales, activations, act_scales, gbias, logits, bmax,
            rows, vocab, hidden, code_stride, scale_stride, logits_stride, mask_output);
    } else if (rows <= 48u) {
        head_screen_fwd_wmma_kernel<3><<<nb, 256, 0, stream>>>(
            codes, scales, activations, act_scales, gbias, logits, bmax,
            rows, vocab, hidden, code_stride, scale_stride, logits_stride, mask_output);
    } else {
        head_screen_fwd_wmma_kernel<4><<<nb, 256, 0, stream>>>(
            codes, scales, activations, act_scales, gbias, logits, bmax,
            rows, vocab, hidden, code_stride, scale_stride, logits_stride, mask_output);
    }
    return hipGetLastError();
}

hipError_t launch_screen_fwd(
    const uint4* codes,
    const uint16_t* scales,
    const _Float16* xh,
    const float* gscale,
    const float* gbias,
    float* logits,
    float* bmax,
    uint32_t rows,
    uint32_t vocab,
    uint32_t hidden,
    uint32_t logits_stride,
    bool mask_output,
    hipStream_t stream) {
    const uint32_t nb = vocab >> 7u;
    const uint32_t groups = hidden >> 7u;
    const bool even_groups = (groups & 1u) == 0u;
    if (rows == 1u) {
        if (even_groups) {
            head_screen_fwd_kernel<1, 2><<<nb, 128, 0, stream>>>(
                codes, scales, xh, gscale, gbias, logits, bmax,
                rows, vocab, hidden, logits_stride, mask_output);
        } else {
            head_screen_fwd_kernel<1, 1><<<nb, 128, 0, stream>>>(
                codes, scales, xh, gscale, gbias, logits, bmax,
                rows, vocab, hidden, logits_stride, mask_output);
        }
    } else {
        head_screen_fwd_kernel<4, 1><<<nb, 128, 0, stream>>>(
            codes, scales, xh, gscale, gbias, logits, bmax,
            rows, vocab, hidden, logits_stride, mask_output);
    }
    return hipGetLastError();
}

hipError_t launch_screen_fwd_bit2_wmma(
    const uint4* codes,
    const uint16_t* scales,
    const int8_t* activations,
    const float* act_scales,
    const float* gbias,
    float* logits,
    float* bmax,
    uint32_t rows,
    uint32_t vocab,
    uint32_t hidden,
    uint32_t code_stride,
    uint32_t scale_stride,
    uint32_t logits_stride,
    bool mask_output,
    hipStream_t stream) {
    const uint32_t nb = vocab >> 7u;
    if (rows <= 16u) {
        head_screen_fwd_bit2_wmma_kernel<1><<<nb, 256, 0, stream>>>(
            codes, scales, activations, act_scales, gbias, logits, bmax,
            rows, vocab, hidden, code_stride, scale_stride, logits_stride, mask_output);
    } else if (rows <= 32u) {
        head_screen_fwd_bit2_wmma_kernel<2><<<nb, 256, 0, stream>>>(
            codes, scales, activations, act_scales, gbias, logits, bmax,
            rows, vocab, hidden, code_stride, scale_stride, logits_stride, mask_output);
    } else if (rows <= 48u) {
        head_screen_fwd_bit2_wmma_kernel<3><<<nb, 256, 0, stream>>>(
            codes, scales, activations, act_scales, gbias, logits, bmax,
            rows, vocab, hidden, code_stride, scale_stride, logits_stride, mask_output);
    } else {
        head_screen_fwd_bit2_wmma_kernel<4><<<nb, 256, 0, stream>>>(
            codes, scales, activations, act_scales, gbias, logits, bmax,
            rows, vocab, hidden, code_stride, scale_stride, logits_stride, mask_output);
    }
    return hipGetLastError();
}

hipError_t launch_screen_fwd_bit2(
    const uint4* codes,
    const uint16_t* scales,
    const _Float16* xh,
    const float* gscale,
    const float* gbias,
    float* logits,
    float* bmax,
    uint32_t rows,
    uint32_t vocab,
    uint32_t hidden,
    uint32_t logits_stride,
    bool mask_output,
    hipStream_t stream) {
    const uint32_t nb = vocab >> 7u;
    const uint32_t groups = hidden >> 7u;
    const bool even_groups = (groups & 1u) == 0u;
    if (rows == 1u) {
        if (even_groups) {
            head_screen_fwd_bit2_kernel<1, 2><<<nb, 128, 0, stream>>>(
                codes, scales, xh, gscale, gbias, logits, bmax,
                rows, vocab, hidden, logits_stride, mask_output);
        } else {
            head_screen_fwd_bit2_kernel<1, 1><<<nb, 128, 0, stream>>>(
                codes, scales, xh, gscale, gbias, logits, bmax,
                rows, vocab, hidden, logits_stride, mask_output);
        }
    } else {
        head_screen_fwd_bit2_kernel<4, 1><<<nb, 128, 0, stream>>>(
            codes, scales, xh, gscale, gbias, logits, bmax,
            rows, vocab, hidden, logits_stride, mask_output);
    }
    return hipGetLastError();
}

hipError_t launch_head_screen_chunk(const HeadScreenArgs& a, hipStream_t stream) {
    const uint32_t groups = a.hidden >> 7u;
    const uint32_t nb = a.vocab >> 7u;
    const uint32_t hot = a.hot > nb ? nb : a.hot;
    const ScratchOffsets o = compute_scratch_offsets(a.rows, a.vocab, a.hidden, hot);
    auto* base = static_cast<uint8_t*>(a.scratch);
    auto* xh = reinterpret_cast<_Float16*>(base + o.xh);
    auto* gscale = reinterpret_cast<float*>(base + o.gscale);
    auto* gbias = reinterpret_cast<float*>(base + o.gbias);
    auto* bmax = reinterpret_cast<float*>(base + o.bmax);
    auto* list = reinterpret_cast<int32_t*>(base + o.list);
    auto* unique_blocks = reinterpret_cast<int32_t*>(base + o.unique_blocks);
    auto* row_masks = reinterpret_cast<uint64_t*>(base + o.row_masks);
    auto* unique_count = reinterpret_cast<uint32_t*>(base + o.unique_count);

    const bool mask_output = a.mask_unselected_logits && hot != 0u;
    const bool is_bit2 = a.mode == HeadScreenMode::Bit2;
    hipError_t err = hipSuccess;
    if (a.rows <= 4u) {
        if (is_bit2) {
            head_screen_prep_bit2_kernel<<<dim3(a.rows, groups), 128, 0, stream>>>(
                a.activations, a.act_scales, xh, gscale, gbias,
                a.hidden, a.code_stride, a.scale_stride);
        } else {
            head_screen_prep_kernel<<<dim3(a.rows, groups), 128, 0, stream>>>(
                a.activations, a.act_scales, xh, gscale, gbias,
                a.hidden, a.code_stride, a.scale_stride);
        }
        err = hipGetLastError();
        if (err != hipSuccess) return err;

        if (is_bit2) {
            err = launch_screen_fwd_bit2(
                static_cast<const uint4*>(a.screen_codes), a.screen_scales, xh, gscale, gbias,
                a.logits, hot != 0u ? bmax : nullptr,
                a.rows, a.vocab, a.hidden, a.logits_stride, mask_output, stream);
        } else {
            err = launch_screen_fwd(
                static_cast<const uint4*>(a.screen_codes), a.screen_scales, xh, gscale, gbias,
                a.logits, hot != 0u ? bmax : nullptr,
                a.rows, a.vocab, a.hidden, a.logits_stride, mask_output, stream);
        }
    } else {
        if (is_bit2) {
            head_screen_prep_wmma_bit2_kernel<<<dim3(a.rows, groups), 32, 0, stream>>>(
                a.activations, gbias, a.hidden, a.code_stride);
        } else {
            head_screen_prep_wmma_kernel<<<dim3(a.rows, groups), 32, 0, stream>>>(
                a.activations, gbias, a.hidden, a.code_stride);
        }
        err = hipGetLastError();
        if (err != hipSuccess) return err;

        if (is_bit2) {
            err = launch_screen_fwd_bit2_wmma(
                static_cast<const uint4*>(a.screen_codes), a.screen_scales,
                a.activations, a.act_scales, gbias,
                a.logits, hot != 0u ? bmax : nullptr,
                a.rows, a.vocab, a.hidden, a.code_stride, a.scale_stride, a.logits_stride,
                mask_output, stream);
        } else {
            err = launch_screen_fwd_wmma(
                static_cast<const uint4*>(a.screen_codes), a.screen_scales,
                a.activations, a.act_scales, gbias,
                a.logits, hot != 0u ? bmax : nullptr,
                a.rows, a.vocab, a.hidden, a.code_stride, a.scale_stride, a.logits_stride,
                mask_output, stream);
        }
    }
    if (err != hipSuccess || hot == 0u) return err;

    const bool single_row = (a.rows == 1u);
    head_screen_pick_kernel<<<a.rows, 512, 0, stream>>>(
        bmax, list, unique_blocks, row_masks, unique_count,
        static_cast<int>(nb), static_cast<int>(hot), single_row);
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    if (!single_row) {
        head_screen_dedup_kernel<<<1, 256, 0, stream>>>(
            list, unique_blocks, row_masks, unique_count, a.rows, nb, hot);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }

    const uint32_t max_unique = single_row ? hot : (a.rows * hot > nb ? nb : a.rows * hot);
    head_screen_refine_kernel<<<max_unique, 256, 0, stream>>>(
        a.activations, a.act_scales, reinterpret_cast<const uint32_t*>(a.trellis), a.svh,
        unique_blocks, row_masks, unique_count, a.logits,
        a.rows, a.hidden, a.code_stride, a.scale_stride, a.logits_stride);
    return hipGetLastError();
}

#if !defined(SHELF_GPU_MCU_HSACO)
thread_local bool tls_draft_override = false;

struct DraftBit2Entry {
    int device = -1;
    const void* source_codes = nullptr;
    const uint16_t* source_scales = nullptr;
    const uint16_t* trellis = nullptr;
    uint32_t vocab = 0u;
    uint32_t hidden = 0u;
    void* bit2_codes = nullptr;
    uint16_t* bit2_scales = nullptr;
    std::size_t bit2_codes_bytes = 0u;
    std::size_t bit2_scales_bytes = 0u;
    const float* primary_logits = nullptr;
};

struct DraftBit2Cache {
    std::mutex mu;
    std::vector<DraftBit2Entry> entries;

    void free_entry(DraftBit2Entry& e) noexcept {
        if (e.bit2_codes != nullptr || e.bit2_scales != nullptr) {
            int cur_dev = -1;
            const bool have_cur = hipGetDevice(&cur_dev) == hipSuccess;
            if (e.device >= 0 && (!have_cur || cur_dev != e.device)) {
                (void)hipSetDevice(e.device);
            }
            if (e.bit2_codes != nullptr) {
                (void)hipFree(e.bit2_codes);
                e.bit2_codes = nullptr;
            }
            if (e.bit2_scales != nullptr) {
                (void)hipFree(e.bit2_scales);
                e.bit2_scales = nullptr;
            }
            e.bit2_codes_bytes = 0u;
            e.bit2_scales_bytes = 0u;
            if (have_cur && cur_dev >= 0 && cur_dev != e.device) {
                (void)hipSetDevice(cur_dev);
            }
        }
    }

    void release_all() noexcept {
        std::lock_guard<std::mutex> lock(mu);
        for (auto& e : entries) {
            free_entry(e);
        }
        entries.clear();
    }

    ~DraftBit2Cache() noexcept {
        release_all();
    }
};

DraftBit2Cache& draft_bit2_cache() noexcept {
    static DraftBit2Cache cache;
    return cache;
}

void prepare_companion_bit2(
    const uint16_t* trellis,
    const uint16_t* svh,
    const void* source_codes,
    const uint16_t* source_scales,
    uint32_t vocab,
    uint32_t hidden,
    hipStream_t stream) {
    if (default_draft_head_screen_mode() != HeadScreenMode::Bit2) return;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess) return;
    const std::size_t need_codes = head_screen_codes_bytes(vocab, hidden, HeadScreenMode::Bit2);
    const std::size_t need_scales = head_screen_scales_bytes(vocab, hidden);
    if (need_codes == 0u || need_scales == 0u) return;

    auto& cache = draft_bit2_cache();
    void* dst_codes = nullptr;
    uint16_t* dst_scales = nullptr;
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        DraftBit2Entry* slot = nullptr;
        for (auto& e : cache.entries) {
            if (e.device == dev && e.source_codes == source_codes) {
                slot = &e;
                break;
            }
        }
        if (slot == nullptr) {
            cache.entries.push_back(DraftBit2Entry{});
            slot = &cache.entries.back();
            slot->device = dev;
            slot->source_codes = source_codes;
        }
        slot->source_scales = source_scales;
        slot->trellis = trellis;
        slot->vocab = vocab;
        slot->hidden = hidden;
        slot->primary_logits = nullptr;
        if (slot->bit2_codes == nullptr || slot->bit2_codes_bytes != need_codes ||
            slot->bit2_scales == nullptr || slot->bit2_scales_bytes != need_scales) {
            cache.free_entry(*slot);
            void* cptr = nullptr;
            void* sptr = nullptr;
            if (hipMalloc(&cptr, need_codes) != hipSuccess) {
                return;
            }
            if (hipMalloc(&sptr, need_scales) != hipSuccess) {
                (void)hipFree(cptr);
                return;
            }
            slot->bit2_codes = cptr;
            slot->bit2_scales = static_cast<uint16_t*>(sptr);
            slot->bit2_codes_bytes = need_codes;
            slot->bit2_scales_bytes = need_scales;
        }
        dst_codes = slot->bit2_codes;
        dst_scales = slot->bit2_scales;
    }

    const dim3 grid(vocab >> 7u, hidden >> 7u);
    build_head_screen_bit2_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(trellis), svh,
        static_cast<uint4*>(dst_codes), dst_scales, vocab, hidden);
    (void)hipGetLastError();
}

bool resolve_companion_bit2_launch(const HeadScreenArgs& a, HeadScreenArgs& out) noexcept {
    if (a.mode != HeadScreenMode::Bit3) return false;
    if (default_draft_head_screen_mode() != HeadScreenMode::Bit2) return false;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess) return false;

    auto& cache = draft_bit2_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    for (auto& e : cache.entries) {
        if (e.device != dev || e.source_codes != a.screen_codes) continue;
        if (e.bit2_codes == nullptr || e.bit2_scales == nullptr) return false;
        if (e.vocab != a.vocab || e.hidden != a.hidden || e.trellis != a.trellis) return false;
        bool use_draft = a.is_draft || tls_draft_override;
        if (!use_draft) {
            if (e.primary_logits == nullptr) {
                e.primary_logits = a.logits;
                return false;
            }
            if (e.primary_logits == a.logits) {
                return false;
            }
            use_draft = true;
        }
        if (!use_draft) return false;
        out = a;
        out.screen_codes = e.bit2_codes;
        out.screen_scales = e.bit2_scales;
        out.mode = HeadScreenMode::Bit2;
        if (out.hot != 0u) {
            const uint32_t nb = a.vocab >> 7u;
            const uint32_t dhot = std::min(default_draft_head_screen_hot(), nb);
            if (dhot < out.hot) out.hot = dhot;
        }
        return true;
    }
    return false;
}
#endif

}

HeadScreenMode parse_head_screen_mode(const char* value, HeadScreenMode fallback) noexcept {
    if (value == nullptr || value[0] == '\0') return fallback;
    if (std::strcmp(value, "off") == 0 || std::strcmp(value, "0") == 0 ||
        std::strcmp(value, "false") == 0 || std::strcmp(value, "no") == 0 ||
        std::strcmp(value, "none") == 0) {
        return HeadScreenMode::Off;
    }
    if (std::strcmp(value, "2") == 0 || std::strcmp(value, "bit2") == 0 ||
        std::strcmp(value, "2bit") == 0) {
        return HeadScreenMode::Bit2;
    }
    if (std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0 ||
        std::strcmp(value, "true") == 0 || std::strcmp(value, "3") == 0 ||
        std::strcmp(value, "bit3") == 0 || std::strcmp(value, "3bit") == 0) {
        return HeadScreenMode::Bit3;
    }
    return fallback;
}

HeadScreenMode default_head_screen_mode() noexcept {
    const char* value = std::getenv("SHELF_HEAD_SCREEN");
    return parse_head_screen_mode(value, HeadScreenMode::Bit3);
}

uint32_t default_head_screen_hot() noexcept {
    const char* value = std::getenv("SHELF_HEAD_SCREEN_HOT");
    if (value == nullptr || value[0] == '\0') return kHeadScreenDefaultHot;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (*value < '0' || *value > '9' || *end != '\0') return kHeadScreenDefaultHot;
    if (parsed > kHeadScreenMaxHot) return kHeadScreenMaxHot;
    return static_cast<uint32_t>(parsed);
}

HeadScreenMode default_draft_head_screen_mode() noexcept {
    const char* value = std::getenv("SHELF_MTP_DRAFT_HEAD_SCREEN_MODE");
    return parse_head_screen_mode(value, HeadScreenMode::Bit3);
}

uint32_t default_draft_head_screen_hot() noexcept {
    const char* value = std::getenv("SHELF_MTP_DRAFT_HEAD_SCREEN_HOT");
    if (value == nullptr || value[0] == '\0') return kHeadScreenDraftDefaultHot;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (*value < '0' || *value > '9' || *end != '\0') return kHeadScreenDraftDefaultHot;
    if (parsed < kHeadScreenDraftMinHot) return kHeadScreenDraftMinHot;
    if (parsed > kHeadScreenDraftMaxHot) return kHeadScreenDraftMaxHot;
    return static_cast<uint32_t>(parsed);
}

#if !defined(SHELF_GPU_MCU_HSACO)
void release_head_screen_draft_cache() noexcept {
    draft_bit2_cache().release_all();
}

ScopedHeadScreenDraftOverride::ScopedHeadScreenDraftOverride(bool active) noexcept
    : prev(tls_draft_override) {
    tls_draft_override = active;
}

ScopedHeadScreenDraftOverride::~ScopedHeadScreenDraftOverride() noexcept {
    tls_draft_override = prev;
}
#endif

std::size_t head_screen_codes_bytes(uint32_t vocab, uint32_t hidden, HeadScreenMode mode) noexcept {
    if ((mode != HeadScreenMode::Bit3 && mode != HeadScreenMode::Bit2) ||
        vocab == 0u || hidden == 0u ||
        (vocab % 128u) != 0u || (hidden % 128u) != 0u ||
        (vocab / 128u) > kHeadScreenMaxBlocks) {
        return 0u;
    }
    const std::size_t groups = static_cast<std::size_t>(hidden >> 7u);
    const std::size_t planes = mode == HeadScreenMode::Bit2 ? 2u : 3u;
    return groups * planes * static_cast<std::size_t>(vocab) * sizeof(uint4);
}

std::size_t head_screen_scales_bytes(uint32_t vocab, uint32_t hidden) noexcept {
    if (vocab == 0u || hidden == 0u ||
        (vocab % 128u) != 0u || (hidden % 128u) != 0u ||
        (vocab / 128u) > kHeadScreenMaxBlocks) {
        return 0u;
    }
    return static_cast<std::size_t>(hidden >> 7u) * static_cast<std::size_t>(vocab) * sizeof(uint16_t);
}

std::size_t head_screen_table_bytes(uint32_t vocab, uint32_t hidden, HeadScreenMode mode) noexcept {
    const std::size_t codes = head_screen_codes_bytes(vocab, hidden, mode);
    if (codes == 0u) return 0u;
    return align_up_256(codes) + align_up_256(head_screen_scales_bytes(vocab, hidden));
}

std::size_t head_screen_scratch_bytes(uint32_t rows, uint32_t vocab, uint32_t hidden, uint32_t hot) noexcept {
    if (rows == 0u || rows > kHeadScreenMaxRows || hot > kHeadScreenMaxHot || vocab == 0u || hidden == 0u ||
        (vocab % 128u) != 0u || (hidden % 128u) != 0u ||
        (vocab / 128u) > kHeadScreenMaxBlocks) {
        return 0u;
    }
    return compute_scratch_offsets(rows, vocab, hidden, hot).total;
}

hipError_t build_head_screen_exl3_mul24(
    const uint16_t* trellis,
    const uint16_t* svh,
    void* codes,
    uint16_t* scales,
    uint32_t vocab,
    uint32_t hidden,
    HeadScreenMode mode,
    hipStream_t stream) {
    if (trellis == nullptr || svh == nullptr || codes == nullptr || scales == nullptr ||
        (mode != HeadScreenMode::Bit3 && mode != HeadScreenMode::Bit2) ||
        vocab == 0u || (vocab % 128u) != 0u ||
        hidden == 0u || (hidden % 128u) != 0u || (vocab / 128u) > kHeadScreenMaxBlocks) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(vocab >> 7u, hidden >> 7u);
    if (mode == HeadScreenMode::Bit2) {
        build_head_screen_bit2_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(trellis), svh,
            static_cast<uint4*>(codes), scales, vocab, hidden);
        return hipGetLastError();
    }
    build_head_screen_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(trellis), svh,
        static_cast<uint4*>(codes), scales, vocab, hidden);
    const hipError_t err = hipGetLastError();
#if !defined(SHELF_GPU_MCU_HSACO)
    if (err == hipSuccess) {
        prepare_companion_bit2(trellis, svh, codes, scales, vocab, hidden, stream);
    }
#endif
    return err;
}

hipError_t launch_head_screen_exl3_mul24(const HeadScreenArgs& a, hipStream_t stream) {
    if (a.screen_codes == nullptr || a.screen_scales == nullptr ||
        (a.hot != 0u && (a.trellis == nullptr || a.svh == nullptr)) ||
        a.activations == nullptr || a.act_scales == nullptr ||
        a.logits == nullptr || a.scratch == nullptr ||
        (a.mode != HeadScreenMode::Bit3 && a.mode != HeadScreenMode::Bit2) ||
        a.rows == 0u || a.rows > kHeadScreenMaxRows ||
        a.vocab == 0u || (a.vocab % 128u) != 0u ||
        a.hidden == 0u || (a.hidden % 128u) != 0u ||
        a.code_stride < a.hidden || (a.code_stride % 8u) != 0u ||
        a.scale_stride < (a.hidden >> 7u) ||
        a.logits_stride < a.vocab ||
        a.hot > kHeadScreenMaxHot ||
        (a.vocab >> 7u) > kHeadScreenMaxBlocks) {
        return hipErrorInvalidValue;
    }
#if !defined(SHELF_GPU_MCU_HSACO)
    HeadScreenArgs resolved{};
    if (resolve_companion_bit2_launch(a, resolved)) {
        return launch_head_screen_chunk(resolved, stream);
    }
#endif
    return launch_head_screen_chunk(a, stream);
}

#if defined(SHELF_GPU_MCU_HSACO)
template <int MR, int PF>
__device__ __forceinline__ void mcu_head_screen_fwd_body(
    const uint4* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const _Float16* __restrict__ xh,
    const float* __restrict__ gscale,
    const float* __restrict__ gbias,
    float* __restrict__ bmax,
    uint32_t rows,
    uint32_t vocab,
    uint32_t hidden) {
    __shared__ float wmax[MR][4];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t j = blockIdx.x * 128u + tid;

    float out[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) out[r] = 0.0f;

    const uint4* col = codes + j;
    uint4 ring[PF][3];
    uint16_t ring_s[PF];
#pragma unroll
    for (int p = 0; p < PF; ++p) {
        const uint32_t g = static_cast<uint32_t>(p) < groups ? static_cast<uint32_t>(p) : (groups - 1u);
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            ring[p][s] = nt_load_u4(col + static_cast<size_t>(3 * g + static_cast<uint32_t>(s)) * vocab);
        }
        ring_s[p] = __builtin_nontemporal_load(scales + static_cast<size_t>(g) * vocab + j);
    }

#pragma clang loop unroll(disable)
    for (uint32_t g0 = 0u; g0 < groups; g0 += static_cast<uint32_t>(PF)) {
#pragma unroll
        for (int pp = 0; pp < PF; ++pp) {
            const uint32_t g = g0 + static_cast<uint32_t>(pp);
            uint4 cur[3];
#pragma unroll
            for (int s = 0; s < 3; ++s) cur[s] = ring[pp][s];
            const float sw = f16_bits_to_f32(ring_s[pp]);
            const uint32_t gn = g + static_cast<uint32_t>(PF);
            if (gn < groups) {
#pragma unroll
                for (int s = 0; s < 3; ++s) {
                    ring[pp][s] = nt_load_u4(col + static_cast<size_t>(3 * gn + static_cast<uint32_t>(s)) * vocab);
                }
                ring_s[pp] = __builtin_nontemporal_load(scales + static_cast<size_t>(gn) * vocab + j);
            }
            screen_accum_group<MR>(cur, xh, gscale, gbias, sw, g, groups, rows, hidden, out);
        }
    }

#pragma unroll
    for (int r = 0; r < MR; ++r) {
        if (static_cast<uint32_t>(r) < rows) {
            const float v = out[r];
            float m = (v == v) ? v : -INFINITY;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
            if (lane == 0u) wmax[r][wave] = m;
        }
    }
    lds_sync();
    if (bmax != nullptr && tid < rows) {
        const float m = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
        bmax[static_cast<size_t>(tid) * nb + blockIdx.x] = m;
    }
}

template <int PF>
__device__ __forceinline__ void mcu_head_screen_fwd_r1_bit1_body(
    const uint4* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const _Float16* __restrict__ xh,
    const float* __restrict__ gscale,
    const float* __restrict__ gbias,
    float* __restrict__ bmax,
    uint32_t vocab,
    uint32_t hidden) {
    __shared__ float wmax[4];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t j = blockIdx.x * 128u + tid;

    float out = 0.0f;
    const uint4* col = codes + j;
    uint4 ring[PF];
    uint16_t ring_s[PF];
#pragma unroll
    for (int p = 0; p < PF; ++p) {
        const uint32_t g = static_cast<uint32_t>(p) < groups ? static_cast<uint32_t>(p) : (groups - 1u);
        ring[p] = nt_load_u4(col + static_cast<size_t>(3u * g + 2u) * vocab);
        ring_s[p] = __builtin_nontemporal_load(scales + static_cast<size_t>(g) * vocab + j);
    }

    constexpr float kBiasScale = 1026.0f / 1027.5f;
    for (uint32_t g0 = 0u; g0 < groups; g0 += static_cast<uint32_t>(PF)) {
#pragma unroll
        for (int pp = 0; pp < PF; ++pp) {
            const uint32_t g = g0 + static_cast<uint32_t>(pp);
            const uint4 cur2 = ring[pp];
            const float sw = f16_bits_to_f32(ring_s[pp]);
            const uint32_t gn = g + static_cast<uint32_t>(PF);
            if (gn < groups) {
                ring[pp] = nt_load_u4(col + static_cast<size_t>(3u * gn + 2u) * vocab);
                ring_s[pp] = __builtin_nontemporal_load(scales + static_cast<size_t>(gn) * vocab + j);
            }
            float acc = 0.0f;
#pragma clang loop unroll(disable)
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t k0 = g * 128u + static_cast<uint32_t>(h * 64 + q * 16);
                    const uint32_t hw = u4_lane(cur2, h * 2 + (q >> 1));
                    const uint32_t hs = (q & 1) ? ((hw >> 6u) & 0x03fc03fcu) : ((hw & 0x00ff00ffu) << 2u);
#if SHELF_HEAD_SCREEN_GFX12
                    const cu32p xr = (cu32p)(xh + k0);
#else
                    const uint32_t* xr = reinterpret_cast<const uint32_t*>(xh + k0);
#endif
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const uint32_t hb = 0x64006400u | ((hs >> static_cast<uint32_t>(p)) & 0x00040004u);
                        acc = fdot2_pair(hb, xr[p], acc);
                    }
                }
            }
#if SHELF_HEAD_SCREEN_GFX12
            const float gs = ((cf32p)gscale)[g];
            const float gb = ((cf32p)gbias)[g];
#else
            const float gs = gscale[g];
            const float gb = gbias[g];
#endif
            out += (sw * gs) * (acc - gb * kBiasScale);
        }
    }

    float m = (out == out) ? out : -INFINITY;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
    if (lane == 0u) wmax[wave] = m;
    lds_sync();
    if (bmax != nullptr && tid == 0u) {
        bmax[blockIdx.x] = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
    }
}

extern "C" __global__ __launch_bounds__(128)
void shelf_gpu_mcu_head_screen_rotate_prep(
    const ::shelf::runtime::gpu_mcu::McuHeadScreenVerifyArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    const uint32_t r = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t groups = a->hidden_size >> 7u;
    if (r < a->rows && g < groups) {
        const ScratchOffsets off = compute_scratch_offsets(a->rows, a->vocab, a->hidden_size, a->hot);
        auto* sb = static_cast<uint8_t*>(a->scratch);
        auto* xh = reinterpret_cast<_Float16*>(sb + off.xh);
        auto* gscale = reinterpret_cast<float*>(sb + off.gscale);
        auto* gbias = reinterpret_cast<float*>(sb + off.gbias);
        __shared__ int8_t s_q[128];
        __shared__ float s_scale;
        __shared__ float wsum[4];
        if (wave == 0u) {
            using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
            const uint32_t col4 = g * 128u + lane * 4u;
            const u32x2_t xp = *reinterpret_cast<const u32x2_t*>(
                a->hidden + static_cast<size_t>(r) * a->input_stride + col4);
            const u32x2_t sp = *reinterpret_cast<const u32x2_t*>(a->suh + col4);
            float v0 = __uint_as_float((xp[0] & 0xFFFFu) << 16u) *
                       f16_bits_to_f32(static_cast<uint16_t>(sp[0] & 0xFFFFu));
            float v1 = __uint_as_float(xp[0] & 0xFFFF0000u) *
                       f16_bits_to_f32(static_cast<uint16_t>(sp[0] >> 16u));
            float v2 = __uint_as_float((xp[1] & 0xFFFFu) << 16u) *
                       f16_bits_to_f32(static_cast<uint16_t>(sp[1] & 0xFFFFu));
            float v3 = __uint_as_float(xp[1] & 0xFFFF0000u) *
                       f16_bits_to_f32(static_cast<uint16_t>(sp[1] >> 16u));
            exl3_detail::fwht128(v0, v1, v2, v3, lane);
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) peak = fmaxf(peak, __shfl_xor(peak, o, 32));
            const float sc = peak * (1.0f / 127.0f);
            const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            auto q8 = [&](float v) -> int8_t {
                return static_cast<int8_t>(static_cast<int32_t>(
                    fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f)));
            };
            const int8_t c0 = q8(v0), c1 = q8(v1), c2 = q8(v2), c3 = q8(v3);
            s_q[lane * 4u + 0u] = c0;
            s_q[lane * 4u + 1u] = c1;
            s_q[lane * 4u + 2u] = c2;
            s_q[lane * 4u + 3u] = c3;
            const uint32_t packed =
                (static_cast<uint32_t>(static_cast<uint8_t>(c0))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8u) |
                (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16u) |
                (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24u);
            *reinterpret_cast<uint32_t*>(
                a->x_codes + static_cast<size_t>(r) * a->code_stride + col4) = packed;
            if (lane == 0u) {
                s_scale = sc;
                a->x_scales[static_cast<size_t>(r) * a->scale_stride + g] = sc;
            }
        }
        lds_sync();
        const float v = static_cast<float>(s_q[tid]) * (1.0f / 128.0f);
        xh[static_cast<size_t>(r) * a->hidden_size + g * 128u + tid] = static_cast<_Float16>(v);
        float sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
        if (lane == 0u) wsum[wave] = sum;
        lds_sync();
        if (tid == 0u) {
            const float tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            gscale[static_cast<size_t>(r) * groups + g] = 128.0f * s_scale;
            gbias[static_cast<size_t>(r) * groups + g] = 1027.5f * tot;
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(128)
void shelf_gpu_mcu_head_screen_fwd_r1(
    const ::shelf::runtime::gpu_mcu::McuHeadScreenVerifyArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const uint32_t rows = a->rows;
    const uint32_t vocab = a->vocab;
    const uint32_t hidden = a->hidden_size;
    const uint32_t hot = a->hot;
    const ScratchOffsets off = compute_scratch_offsets(rows, vocab, hidden, hot);
    auto* sb = static_cast<uint8_t*>(a->scratch);
    mcu_head_screen_fwd_r1_bit1_body<2>(
        static_cast<const uint4*>(a->screen_codes),
        a->screen_scales,
        reinterpret_cast<const _Float16*>(sb + off.xh),
        reinterpret_cast<const float*>(sb + off.gscale),
        reinterpret_cast<const float*>(sb + off.gbias),
        reinterpret_cast<float*>(sb + off.bmax),
        vocab, hidden);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(128)
void shelf_gpu_mcu_head_screen_fwd_r4(
    const ::shelf::runtime::gpu_mcu::McuHeadScreenVerifyArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const uint32_t rows = a->rows;
    const uint32_t vocab = a->vocab;
    const uint32_t hidden = a->hidden_size;
    const uint32_t hot = a->hot;
    const ScratchOffsets off = compute_scratch_offsets(rows, vocab, hidden, hot);
    auto* sb = static_cast<uint8_t*>(a->scratch);
    mcu_head_screen_fwd_body<4, 2>(
        static_cast<const uint4*>(a->screen_codes),
        a->screen_scales,
        reinterpret_cast<const _Float16*>(sb + off.xh),
        reinterpret_cast<const float*>(sb + off.gscale),
        reinterpret_cast<const float*>(sb + off.gbias),
        reinterpret_cast<float*>(sb + off.bmax),
        rows, vocab, hidden);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(512)
void shelf_gpu_mcu_head_screen_pick(
    const ::shelf::runtime::gpu_mcu::McuHeadScreenVerifyArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const ScratchOffsets off = compute_scratch_offsets(a->rows, a->vocab, a->hidden_size, a->hot);
    auto* sb = static_cast<uint8_t*>(a->scratch);
    const uint32_t nb = a->vocab >> 7u;
    head_screen_pick_body(
        reinterpret_cast<const float*>(sb + off.bmax),
        reinterpret_cast<int32_t*>(sb + off.list),
        reinterpret_cast<int32_t*>(sb + off.unique_blocks),
        reinterpret_cast<uint64_t*>(sb + off.row_masks),
        reinterpret_cast<uint32_t*>(sb + off.unique_count),
        static_cast<int>(nb), static_cast<int>(a->hot), a->rows == 1u);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_head_screen_dedup(
    const ::shelf::runtime::gpu_mcu::McuHeadScreenVerifyArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    if (a->rows > 1u) {
        const ScratchOffsets off = compute_scratch_offsets(a->rows, a->vocab, a->hidden_size, a->hot);
        auto* sb = static_cast<uint8_t*>(a->scratch);
        head_screen_dedup_body(
            reinterpret_cast<const int32_t*>(sb + off.list),
            reinterpret_cast<int32_t*>(sb + off.unique_blocks),
            reinterpret_cast<uint64_t*>(sb + off.row_masks),
            reinterpret_cast<uint32_t*>(sb + off.unique_count),
            a->rows, a->vocab >> 7u, a->hot);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_head_screen_refine_argmax(
    const ::shelf::runtime::gpu_mcu::McuHeadScreenVerifyArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const ScratchOffsets off = compute_scratch_offsets(a->rows, a->vocab, a->hidden_size, a->hot);
    auto* sb = static_cast<uint8_t*>(a->scratch);
    if (a->full_logits != nullptr) {
        const uint32_t offset = a->trace_offset != nullptr ? *a->trace_offset : 0u;
        head_screen_refine_body<false, false, true>(
            a->x_codes, a->x_scales, reinterpret_cast<const uint32_t*>(a->trellis),
            a->svh, nullptr, nullptr, nullptr, a->full_logits + static_cast<size_t>(offset) * a->vocab,
            nullptr, nullptr, 0u,
            a->rows, a->hidden_size, a->code_stride, a->scale_stride, a->vocab);
        ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
        return;
    }
    head_screen_refine_body<true, true>(
        a->x_codes, a->x_scales,
        reinterpret_cast<const uint32_t*>(a->trellis),
        a->svh,
        reinterpret_cast<const int32_t*>(sb + off.unique_blocks),
        reinterpret_cast<const uint64_t*>(sb + off.row_masks),
        reinterpret_cast<const uint32_t*>(sb + off.unique_count),
        nullptr, a->refine_max_val, a->refine_max_id, a->max_unique,
        a->rows, a->hidden_size, a->code_stride, a->scale_stride, 0u);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}
#endif

}
