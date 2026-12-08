#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <shelf/quantization/exl3/exl3_int8.h>

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace shelf::kernel {
namespace {

using namespace exl3_detail::mul24;

#if defined(__gfx1200__) || defined(__gfx1201__)
#define SHELF_HEAD_SCREEN_GFX12 1
#else
#define SHELF_HEAD_SCREEN_GFX12 0
#endif

constexpr std::size_t kScratchAlign = 256u;

inline std::size_t align_up_256(std::size_t v) noexcept {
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

inline ScratchOffsets compute_scratch_offsets(uint32_t rows, uint32_t vocab, uint32_t hidden, uint32_t hot) noexcept {
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t eff_hot = hot > nb ? nb : hot;
    const std::size_t max_picks = static_cast<std::size_t>(rows) * (eff_hot > 0u ? eff_hot : 1u);
    ScratchOffsets o{};
    std::size_t cur = 0u;
    o.xh = cur;
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * hidden * sizeof(uint16_t));
    o.gscale = cur;
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * groups * sizeof(float));
    o.gbias = cur;
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * groups * sizeof(float));
    o.bmax = cur;
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * nb * sizeof(float));
    o.list = cur;
    cur = align_up_256(cur + max_picks * sizeof(int32_t));
    o.unique_blocks = cur;
    cur = align_up_256(cur + max_picks * sizeof(int32_t));
    o.row_masks = cur;
    cur = align_up_256(cur + max_picks * sizeof(uint32_t));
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
            logits[static_cast<size_t>(r) * logits_stride + j] = mask_output ? -INFINITY : v;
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

__global__ void __launch_bounds__(512) head_screen_pick_kernel(
    const float* __restrict__ bmax,
    int32_t* __restrict__ list,
    int32_t* __restrict__ unique_blocks,
    uint32_t* __restrict__ row_masks,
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
                row_masks[tid] = 1u;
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
            row_masks[pos] = 1u;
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

__global__ void __launch_bounds__(256) head_screen_dedup_kernel(
    const int32_t* __restrict__ list,
    int32_t* __restrict__ unique_blocks,
    uint32_t* __restrict__ row_masks,
    uint32_t* __restrict__ unique_count,
    uint32_t rows,
    uint32_t nb,
    uint32_t hot) {
    __shared__ uint32_t seen_mask[kHeadScreenMaxBlocks];
    __shared__ uint32_t wave_totals[8];
    __shared__ uint32_t wave_bases[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    for (uint32_t i = tid; i < nb; i += 256u) seen_mask[i] = 0u;
    lds_sync();

    const uint32_t total_picks = rows * hot;
    for (uint32_t i = tid; i < total_picks; i += 256u) {
        const int32_t blk = list[i];
        if (blk >= 0 && static_cast<uint32_t>(blk) < nb) {
            const uint32_t r = i / hot;
            atomicOr(&seen_mask[blk], 1u << r);
        }
    }
    lds_sync();

    uint32_t my_cnt = 0u;
    const uint32_t base_blk = tid * 8u;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t b = base_blk + k;
        if (b < nb && seen_mask[b] != 0u) ++my_cnt;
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
            const uint32_t mask = seen_mask[b];
            if (mask != 0u) {
                unique_blocks[out_pos] = static_cast<int32_t>(b);
                row_masks[out_pos] = mask;
                ++out_pos;
            }
        }
    }
}

__global__ void __launch_bounds__(256) head_screen_refine_kernel(
    const int8_t* __restrict__ codes,
    const float* __restrict__ act_scales,
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ svh,
    const int32_t* __restrict__ unique_blocks,
    const uint32_t* __restrict__ row_masks,
    const uint32_t* __restrict__ unique_count,
    float* __restrict__ logits,
    uint32_t rows,
    uint32_t hidden,
    uint32_t code_stride,
    uint32_t scale_stride,
    uint32_t logits_stride) {
    if (blockIdx.x >= *unique_count) return;
    const uint32_t rmask = row_masks[blockIdx.x];
    if (rmask == 0u) return;
    const uint32_t blk = static_cast<uint32_t>(unique_blocks[blockIdx.x]);

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t nt = blk * 8u + wave;
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t groups = hidden >> 7u;

    __shared__ __align__(16) float epi[kHeadScreenMaxRows * 128u];

#if SHELF_HEAD_SCREEN_GFX12
    constexpr uint32_t kWords = 48u;
    constexpr uint32_t kBits = 1536u;
    const uint32_t base_bit = (lane * 48u + 6u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;

    const bool arow_ok = col < rows;
    const int8_t* arow = codes + static_cast<size_t>(arow_ok ? col : 0u) * code_stride + half * 8u;

    float accf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) accf[i] = 0.0f;

    const uint32_t* tile_base = trellis + static_cast<size_t>(nt) * (hidden >> 4u) * kWords;
    const uint32_t* wp0 = tile_base + i0;
    const uint32_t* wp1 = tile_base + i1;
    const uint32_t* wp2 = tile_base + i2;

    uint32_t cur[8][3];
    uint32_t nxt[8][3];
#pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        cur[s][0] = wp0[s * kWords];
        cur[s][1] = wp1[s * kWords];
        cur[s][2] = wp2[s * kWords];
    }

    for (uint32_t g = 0u; g < groups; ++g) {
        if (g + 1u < groups) {
#pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                nxt[s][0] = wp0[(8u + s) * kWords];
                nxt[s][1] = wp1[(8u + s) * kWords];
                nxt[s][2] = wp2[(8u + s) * kWords];
            }
        }
        int32x2_t afrag[8];
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            afrag[s] = *reinterpret_cast<const int32x2_t*>(arow + g * 128u + s * 16u);
            if (!arow_ok) {
                afrag[s][0] = 0;
                afrag[s][1] = 0;
            }
        }
        int32x8_t acc{};
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t w0 = cur[s][0];
            const uint32_t w1 = cur[s][1];
            const uint32_t w2 = cur[s][2];
            uint32_t packed[2] = {0u, 0u};
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t pos = off + i * 6u;
                const uint32_t e = pos + 16u;
                const uint32_t wl = (e - 1u) >> 5u;
                const uint32_t r = 32u - (e - 32u * wl);
                const uint32_t lo = wl == 0u ? w0 : (wl == 1u ? w1 : w2);
                const uint32_t hi = wl == 0u ? 0u : (wl == 1u ? w0 : w1);
                const uint32_t state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
                const uint32_t b3 =
                    __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false);
                packed[i >> 2u] |= (b3 >> 2u) << ((i & 3u) * 8u);
            }
            const int32x2_t b{
                static_cast<int32_t>(packed[0] ^ 0x80808080u),
                static_cast<int32_t>(packed[1] ^ 0x80808080u)};
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[s], true, b, acc, false);
        }
        if (g + 1u < groups) {
#pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                cur[s][0] = nxt[s][0];
                cur[s][1] = nxt[s][1];
                cur[s][2] = nxt[s][2];
            }
        }
        wp0 += 8u * kWords;
        wp1 += 8u * kWords;
        wp2 += 8u * kWords;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t m = half * 8u + static_cast<uint32_t>(i);
            const float sa = m < rows ? act_scales[static_cast<size_t>(m) * scale_stride + g] : 0.0f;
            accf[i] += static_cast<float>(acc[i]) * sa;
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t m = half * 8u + static_cast<uint32_t>(i);
        if (m < rows && ((rmask >> m) & 1u) != 0u) {
            epi[m * 128u + wave * 16u + col] =
                accf[i] * ::shelf::quantization::exl3::kExl3Int8GridStep;
        }
    }
#else
    constexpr uint32_t kWords = 48u;
    constexpr uint32_t kBits = 1536u;
    const uint32_t base_bit = (lane * 48u + 6u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;
    const uint32_t k_half = half * 8u;
    float accf[kHeadScreenMaxRows];
#pragma unroll
    for (uint32_t m = 0u; m < kHeadScreenMaxRows; ++m) accf[m] = 0.0f;
    const uint32_t* tile_base = trellis + static_cast<size_t>(nt) * (hidden >> 4u) * kWords;
    for (uint32_t g = 0u; g < groups; ++g) {
        int32_t acc[kHeadScreenMaxRows]{};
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
            for (uint32_t m = 0u; m < rows; ++m) {
                if (((rmask >> m) & 1u) == 0u) continue;
                const int8_t* xr = codes + static_cast<size_t>(m) * code_stride + g * 128u + s * 16u + k_half;
                int32_t dot = 0;
                for (uint32_t i = 0u; i < 8u; ++i) dot += static_cast<int32_t>(xr[i]) * static_cast<int32_t>(wq[i]);
                acc[m] += dot;
            }
        }
        for (uint32_t m = 0u; m < rows; ++m) {
            if (((rmask >> m) & 1u) == 0u) continue;
            const int32_t total = acc[m] + __shfl_xor(acc[m], 16, 32);
            if (half == 0u) {
                accf[m] += static_cast<float>(total) * act_scales[static_cast<size_t>(m) * scale_stride + g];
            }
        }
    }
    if (half == 0u) {
        for (uint32_t m = 0u; m < rows; ++m) {
            if (((rmask >> m) & 1u) != 0u) {
                epi[m * 128u + wave * 16u + col] =
                    accf[m] * ::shelf::quantization::exl3::kExl3Int8GridStep;
            }
        }
    }
#endif

    lds_sync();

    for (uint32_t lm = wave; lm < rows; lm += 8u) {
        if (((rmask >> lm) & 1u) == 0u) continue;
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
        float* dst = logits + static_cast<size_t>(lm) * logits_stride + out_col;
        if ((logits_stride & 3u) == 0u) {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
        } else {
            dst[0] = v0;
            dst[1] = v1;
            dst[2] = v2;
            dst[3] = v3;
        }
    }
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
    } else if (rows <= 4u) {
        head_screen_fwd_kernel<4, 1><<<nb, 128, 0, stream>>>(
            codes, scales, xh, gscale, gbias, logits, bmax,
            rows, vocab, hidden, logits_stride, mask_output);
    } else {
        head_screen_fwd_kernel<8, 1><<<nb, 128, 0, stream>>>(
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
    auto* row_masks = reinterpret_cast<uint32_t*>(base + o.row_masks);
    auto* unique_count = reinterpret_cast<uint32_t*>(base + o.unique_count);

    head_screen_prep_kernel<<<dim3(a.rows, groups), 128, 0, stream>>>(
        a.activations, a.act_scales, xh, gscale, gbias,
        a.hidden, a.code_stride, a.scale_stride);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    const bool mask_output = a.mask_unselected_logits && hot != 0u;
    err = launch_screen_fwd(
        static_cast<const uint4*>(a.screen_codes), a.screen_scales, xh, gscale, gbias,
        a.logits, hot != 0u ? bmax : nullptr,
        a.rows, a.vocab, a.hidden, a.logits_stride, mask_output, stream);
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

}

HeadScreenMode parse_head_screen_mode(const char* value, HeadScreenMode fallback) noexcept {
    if (value == nullptr || value[0] == '\0') return fallback;
    if (std::strcmp(value, "off") == 0 || std::strcmp(value, "0") == 0 ||
        std::strcmp(value, "false") == 0 || std::strcmp(value, "no") == 0 ||
        std::strcmp(value, "none") == 0) {
        return HeadScreenMode::Off;
    }
    if (std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0 ||
        std::strcmp(value, "true") == 0 || std::strcmp(value, "3bit") == 0) {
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

std::size_t head_screen_codes_bytes(uint32_t vocab, uint32_t hidden, HeadScreenMode mode) noexcept {
    if (mode != HeadScreenMode::Bit3 || vocab == 0u || hidden == 0u ||
        (vocab % 128u) != 0u || (hidden % 128u) != 0u ||
        (vocab / 128u) > kHeadScreenMaxBlocks) {
        return 0u;
    }
    const std::size_t groups = static_cast<std::size_t>(hidden >> 7u);
    return groups * 3u * static_cast<std::size_t>(vocab) * sizeof(uint4);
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
        mode != HeadScreenMode::Bit3 || vocab == 0u || (vocab % 128u) != 0u ||
        hidden == 0u || (hidden % 128u) != 0u || (vocab / 128u) > kHeadScreenMaxBlocks) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(vocab >> 7u, hidden >> 7u);
    build_head_screen_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(trellis), svh,
        static_cast<uint4*>(codes), scales, vocab, hidden);
    return hipGetLastError();
}

hipError_t launch_head_screen_exl3_mul24(const HeadScreenArgs& a, hipStream_t stream) {
    if (a.screen_codes == nullptr || a.screen_scales == nullptr ||
        (a.hot != 0u && (a.trellis == nullptr || a.svh == nullptr)) ||
        a.activations == nullptr || a.act_scales == nullptr ||
        a.logits == nullptr || a.scratch == nullptr ||
        a.mode != HeadScreenMode::Bit3 ||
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
    return launch_head_screen_chunk(a, stream);
}

}
