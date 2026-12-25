#if defined(SHELF_GPU_MCU_HSACO)

#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/models/inkling2/mcu_decode_abi.h>
#include <shelf/models/inkling2/rotg4_128.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace shelf::inkling2 {
namespace {

using short2_t = short __attribute__((ext_vector_type(2)));
using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
template <typename T>
using GlobalPtr = T __attribute__((address_space(1)))*;
template <typename T>
using ConstGlobalPtr = const T __attribute__((address_space(1)))*;

constexpr float kInvSqrt128 = 0.08838834764831844f;

template <typename T>
__device__ __forceinline__ ConstGlobalPtr<T> as_global(const T* p) {
    return (ConstGlobalPtr<T>)(p);
}

template <typename T>
__device__ __forceinline__ GlobalPtr<T> as_global(T* p) {
    return (GlobalPtr<T>)(p);
}

__device__ __forceinline__ uint32_t uniform_u32(uint32_t v) {
    return __builtin_amdgcn_readfirstlane(v);
}

__device__ __forceinline__ bool uniform_bool(bool v) {
    return __builtin_amdgcn_readfirstlane(v ? 1u : 0u) != 0u;
}

__device__ __forceinline__ uint32_t active_grid() {
    return __builtin_amdgcn_readfirstlane(gridDim.x);
}

__device__ __forceinline__ uint32_t load_nt_u32(ConstGlobalPtr<uint32_t> p) {
    return __builtin_nontemporal_load(p);
}

__device__ __forceinline__ uint2 load_nt_u2(ConstGlobalPtr<uint8_t> p) {
    const u32x2_t v = __builtin_nontemporal_load(reinterpret_cast<ConstGlobalPtr<u32x2_t>>(p));
    return make_uint2(v[0], v[1]);
}

__device__ __forceinline__ uint4 load_nt_u4(ConstGlobalPtr<uint8_t> p) {
    const u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<ConstGlobalPtr<u32x4_t>>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ void grid_barrier(
    Inkling2McuCtrl* ctrl, uint64_t& base_epoch, uint32_t tid, uint32_t grid) {
    GlobalPtr<Inkling2McuCtrl> gctrl = as_global(ctrl);
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    if (tid == 0u) {
        const uint64_t target = ++base_epoch;
        const uint64_t expected = (grid == kInkling2McuGrid)
            ? (target << 7u)
            : (target * static_cast<uint64_t>(grid));
        const uint64_t old = __scoped_atomic_fetch_add(
            &gctrl->arrival, 1ull, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (old == expected - 1ull) {
            __scoped_atomic_store_n(&gctrl->flag, target, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(&gctrl->flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) <
                   target) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    lds_barrier();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

__device__ __forceinline__ float bf16_val(bf16_t x) {
    return __uint_as_float(static_cast<uint32_t>(x.data) << 16u);
}

__device__ __forceinline__ bf16_t to_bf16(float x) {
    const uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return bf16_t{0x7fc0u};
    return bf16_t{static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u)};
}

__device__ __forceinline__ float bf_round(float x) {
    return bf16_val(to_bf16(x));
}

__device__ __forceinline__ float f16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float soft_cap(float x, float cap) {
    return cap * tanhf(x / cap);
}

__device__ __forceinline__ float lo_bf16(uint32_t w) {
    return __uint_as_float(w << 16u);
}

__device__ __forceinline__ float hi_bf16(uint32_t w) {
    return __uint_as_float(w & 0xffff0000u);
}

__device__ __forceinline__ float fdot2_bf16(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(
        __builtin_bit_cast(short2_t, a), __builtin_bit_cast(short2_t, b), acc, false);
}

__device__ __forceinline__ uint32_t i8x2_to_bf16x2_u32(int32_t a, int32_t b) {
    const uint32_t fa = __float_as_uint(static_cast<float>(a));
    const uint32_t fb = __float_as_uint(static_cast<float>(b));
    return __builtin_amdgcn_perm(fb, fa, 0x07060302u);
}

__device__ __forceinline__ int32_t signed_dot4(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

__device__ __forceinline__ float block_sum_256(float v, float* red, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        v += __shfl_down(v, off, 32);
    }
    if (lane == 0u) red[wave] = v;
    lds_barrier();
    const float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    lds_barrier();
    return tot;
}

__device__ __forceinline__ float block_sum_128_in_256(float v, float* red, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    float x = (tid < 128u) ? v : 0.0f;
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        x += __shfl_down(x, off, 32);
    }
    if (lane == 0u && wave < 4u) red[wave] = x;
    lds_barrier();
    const float tot = red[0] + red[1] + red[2] + red[3];
    lds_barrier();
    return tot;
}

struct alignas(16) Inkling2McuSharedMem {
    alignas(16) uint8_t args_buf[sizeof(Inkling2McuDecodeArgs)];
    alignas(16) uint8_t ld_buf[sizeof(Inkling2McuLayerDesc)];
    alignas(16) uint8_t st_buf[sizeof(Inkling2McuStateDesc)];
    alignas(16) Inkling2McuVisitDesc visit;
    uint64_t* chain_ctr;
    uint64_t base_epoch;
    uint32_t cta;
    uint32_t block;
    int32_t pos;
    uint32_t visit_idx;
    uint32_t phase;
    float* attn_conv_dst;
    float red[32];
    float scores[kInkling2McuStackRows];
    float inv[kInkling2McuStackRows];
    union {
        float yprime[128];
        float exp_y[8][128];
        struct {
            float w[2][3][64];
            float rel_r[3][16];
            float prev[3];
            float denom[3];
            float mx[3];
            float g4_lut[16];
        } attn_gqa;
        float mix_red[14][8];
        float rank[kInkling2McuGateRank];
        float attn_weights[32];
    } u;
};

static_assert(sizeof(Inkling2McuSharedMem) <= 16384u);

__device__ __forceinline__ void quantize_128_vec_suh(
    const bf16_t* x128,
    const uint16_t* suh128,
    uint32_t lane,
    uint32_t* dst_codes,
    float* dst_scale) {
    const uint32_t off = lane * 4u;
    const uint2 raw = *reinterpret_cast<const uint2*>(x128 + off);
    const uint2 hs = *reinterpret_cast<const uint2*>(suh128 + off);
    float v0 = lo_bf16(raw.x) * f16_to_f32(static_cast<uint16_t>(hs.x & 0xffffu));
    float v1 = hi_bf16(raw.x) * f16_to_f32(static_cast<uint16_t>(hs.x >> 16u));
    float v2 = lo_bf16(raw.y) * f16_to_f32(static_cast<uint16_t>(hs.y & 0xffffu));
    float v3 = hi_bf16(raw.y) * f16_to_f32(static_cast<uint16_t>(hs.y >> 16u));
    ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
    float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (uint32_t step = 16u; step > 0u; step >>= 1u) {
        peak = fmaxf(peak, __shfl_xor(peak, step, 32));
    }
    const float scale = peak / 127.0f;
    auto qbyte = [&](float v) -> uint32_t {
        const float q = scale > 0.0f ? fminf(fmaxf(rintf(v / scale), -128.0f), 127.0f) : 0.0f;
        return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xffu;
    };
    dst_codes[lane] = qbyte(v0) | (qbyte(v1) << 8u) | (qbyte(v2) << 16u) | (qbyte(v3) << 24u);
    if (lane == 0u) *dst_scale = scale;
}

__device__ __forceinline__ void quantize_128_chunk_suh(
    const bf16_t* x,
    const uint16_t* suh,
    uint32_t chunk,
    uint32_t lane,
    uint32_t* dst_codes,
    float* dst_scale) {
    quantize_128_vec_suh(x + chunk * 128u, suh + chunk * 128u, lane, dst_codes, dst_scale);
}

__device__ __forceinline__ int32x2_t decode_exl3_rate8_with_w0(
    uint32_t w1, uint32_t w0, uint32_t bias_c) {
    using namespace ::shelf::kernel::exl3_detail::mul24;
    int32x2_t a;
    a[1] = fast_pack4_b3_signed(
        __builtin_amdgcn_ubfe(w1, 12u, 16u),
        __builtin_amdgcn_ubfe(w1, 8u, 16u),
        __builtin_amdgcn_ubfe(w1, 4u, 16u),
        w1 & 0xFFFFu, bias_c);
    const uint32_t u_hi = __builtin_amdgcn_alignbit(w0, w1, 20u);
    a[0] = fast_pack4_b3_signed(
        __builtin_amdgcn_ubfe(u_hi, 8u, 16u),
        __builtin_amdgcn_ubfe(u_hi, 4u, 16u),
        u_hi & 0xFFFFu,
        w1 >> 16u, bias_c);
    return a;
}

__device__ __forceinline__ void exl3_dot1_rate8(
    bool nmajor,
    const uint32_t* trellis_base,
    uint32_t local_nt_base,
    const uint32_t* q_codes,
    const float* q_scales,
    uint32_t n,
    uint32_t k,
    uint32_t kc0,
    uint32_t kc1,
    float* out128,
    uint32_t tid) {
    const bool nm_u = uniform_bool(nmajor);
    const uint32_t kc0_u = uniform_u32(kc0);
    const uint32_t kc1_u = uniform_u32(kc1);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t k_tiles_total = k >> 4u;
    const uint32_t n_tiles_total = n >> 4u;
    const uint32_t local_nt = local_nt_base + warp;
    constexpr uint32_t kWords = 32u;
    const uint32_t kt_stride = nm_u ? kWords : (n_tiles_total * kWords);
    const uint64_t base_tile = nm_u
        ? (static_cast<uint64_t>(local_nt) * k_tiles_total + static_cast<uint64_t>(kc0_u) * 8u)
        : (static_cast<uint64_t>(kc0_u) * 8u * n_tiles_total + local_nt);

    float acc = 0.0f;
    if (kc0_u < kc1_u) {
        ConstGlobalPtr<uint32_t> qc_g = as_global(q_codes);
        ConstGlobalPtr<float> qs_g = as_global(q_scales);
        ConstGlobalPtr<uint32_t> wp_fast = as_global(trellis_base) + base_tile * kWords + lane;
        uint32_t bias_c = 0x80C0u;
        asm("" : "+v"(bias_c));
        const uint32_t prev_lane = (lane + 31u) & 31u;

        uint32_t cur[4]{};
        uint32_t nxt[4]{};
        auto load4 = [&](uint32_t dst[4]) {
            if (nm_u) {
#pragma unroll
                for (uint32_t s_i = 0u; s_i < 4u; ++s_i) {
                    dst[s_i] = load_nt_u32(wp_fast + s_i * 32u);
                }
                wp_fast += 128u;
            } else {
#pragma unroll
                for (uint32_t s_i = 0u; s_i < 4u; ++s_i) {
                    dst[s_i] = load_nt_u32(wp_fast);
                    wp_fast += kt_stride;
                }
            }
        };
        auto step_tile = [&](uint32_t w1, uint32_t qw, int32_t& acci, uint32_t sl0) {
            const uint32_t w0 = static_cast<uint32_t>(__shfl(static_cast<int>(w1), static_cast<int>(prev_lane)));
            const int32x2_t a = decode_exl3_rate8_with_w0(w1, w0, bias_c);
            const uint32_t b0 = static_cast<uint32_t>(__shfl(static_cast<int>(qw), static_cast<int>(sl0)));
            const uint32_t b1 = static_cast<uint32_t>(__shfl(static_cast<int>(qw), static_cast<int>(sl0 + 1u)));
            acci = signed_dot4(a[0], static_cast<int32_t>(b0), acci);
            acci = signed_dot4(a[1], static_cast<int32_t>(b1), acci);
        };

        load4(cur);
#pragma clang loop unroll(disable)
        for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
            const uint32_t qw = qc_g[static_cast<size_t>(kc) * 32u + lane];
            int32_t acci = 0;
#pragma clang loop unroll(disable)
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                const uint32_t kh_lane = kh * 16u + lane_high * 2u;
                step_tile(cur[0], qw, acci, kh_lane);
                __builtin_amdgcn_sched_barrier(0);
                if (kh == 0u || kc + 1u < kc1_u) {
                    load4(nxt);
                }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (uint32_t ks = 1u; ks < 4u; ++ks) {
                    step_tile(cur[ks], qw, acci, kh_lane + ks * 4u);
                }
                if (kh == 0u || kc + 1u < kc1_u) {
#pragma unroll
                    for (uint32_t s_i = 0u; s_i < 4u; ++s_i) cur[s_i] = nxt[s_i];
                }
            }
            acci += __shfl_xor(acci, 16u);
            acc += static_cast<float>(acci) * qs_g[kc];
        }
    }

    if (lane_high == 0u) {
        out128[warp * 16u + lane16] = acc * ::shelf::quantization::exl3::kExl3Int8GridStep;
    }
    lds_barrier();
}

__device__ __forceinline__ void rotate_out_128_vec(
    const float* yprime128, const uint16_t* svh128, float (&v)[4], uint32_t lane) {
    v[0] = yprime128[lane * 4u + 0u];
    v[1] = yprime128[lane * 4u + 1u];
    v[2] = yprime128[lane * 4u + 2u];
    v[3] = yprime128[lane * 4u + 3u];
    ::shelf::kernel::exl3_detail::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        v[j] = (v[j] * kInvSqrt128) * f16_to_f32(svh128[lane * 4u + j]);
    }
}

__device__ __forceinline__ float conv_channel(
    const bf16_t* weight,
    const float* dynamic,
    bf16_t* history,
    int32_t pos,
    int32_t ch,
    int32_t width,
    int32_t head_dim_w,
    int32_t kernel,
    float x) {
    const bool dyn = dynamic != nullptr;
    float acc = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < static_cast<int32_t>(kInkling2McuTaps); ++k) {
        const int32_t lag = dyn ? k : (static_cast<int32_t>(kInkling2McuTaps) - 1 - k);
        if (lag > pos) continue;
        const float tap = dyn
            ? (bf16_val(weight[k * width + ch]) + dynamic[(ch / head_dim_w) * static_cast<int32_t>(kInkling2McuTaps) + k])
            : bf16_val(weight[ch * static_cast<int32_t>(kInkling2McuTaps) + k]);
        const float sample = lag
            ? bf16_val(history[((pos - lag) % static_cast<int32_t>(kInkling2McuHistoryRing)) * width + ch])
            : x;
        acc += sample * tap;
    }
    history[(pos % static_cast<int32_t>(kInkling2McuHistoryRing)) * width + ch] = to_bf16(x);
    return bf_round((acc + x) * rsqrtf(static_cast<float>(kernel * (dyn ? 2 : 1) + 1)));
}

__device__ __forceinline__ float dot64_i8(const int8_t* codes, const fp16_t* scales, const float* rank) {
    float tot = 0.0f;
#pragma clang loop unroll(disable)
    for (uint32_t h = 0u; h < 2u; ++h) {
        float acc = 0.0f;
        const uint32_t base = h * 32u;
#pragma clang loop unroll(disable)
        for (uint32_t j = 0u; j < 32u; j += 8u) {
            const uint2 v = *reinterpret_cast<const uint2*>(codes + base + j);
            const uint32_t w0 = v.x;
            const uint32_t w1 = v.y;
            acc += rank[base + j + 0u] * static_cast<float>(static_cast<int8_t>(w0 & 0xFFu));
            acc += rank[base + j + 1u] * static_cast<float>(static_cast<int8_t>((w0 >> 8u) & 0xFFu));
            acc += rank[base + j + 2u] * static_cast<float>(static_cast<int8_t>((w0 >> 16u) & 0xFFu));
            acc += rank[base + j + 3u] * static_cast<float>(static_cast<int8_t>((w0 >> 24u) & 0xFFu));
            acc += rank[base + j + 4u] * static_cast<float>(static_cast<int8_t>(w1 & 0xFFu));
            acc += rank[base + j + 5u] * static_cast<float>(static_cast<int8_t>((w1 >> 8u) & 0xFFu));
            acc += rank[base + j + 6u] * static_cast<float>(static_cast<int8_t>((w1 >> 16u) & 0xFFu));
            acc += rank[base + j + 7u] * static_cast<float>(static_cast<int8_t>((w1 >> 24u) & 0xFFu));
        }
        tot += acc * static_cast<float>(scales[h].value);
    }
    return tot;
}

__device__ __forceinline__ float dot64_bf16(const bf16_t* w, const float* rank) {
    float acc = 0.0f;
#pragma clang loop unroll(disable)
    for (uint32_t j = 0u; j < kInkling2McuGateRank; j += 2u) {
        const uint32_t v = *reinterpret_cast<const uint32_t*>(w + j);
        acc += rank[j] * lo_bf16(v) + rank[j + 1u] * hi_bf16(v);
    }
    return acc;
}

__device__ __forceinline__ void controller_unified(
    const Inkling2McuLayerDesc& ld,
    const Inkling2McuDecodeArgs& args,
    uint32_t count,
    bool is_mlp,
    bf16_t* out_base,
    Inkling2McuSharedMem& s,
    uint32_t cta,
    uint32_t grid,
    uint32_t tid) {
    const uint32_t down_total = uniform_u32(count * kInkling2McuGateRank);
#pragma clang loop unroll(disable)
    for (uint32_t idx = cta; idx < down_total; idx += grid) {
        const uint32_t slot = idx / kInkling2McuGateRank;
        const uint32_t row = idx - slot * kInkling2McuGateRank;
        const auto& c = ld.controllers[is_mlp ? 3u : slot];
        const bf16_t* pair = args.decode_pair + static_cast<size_t>(slot) * (2u * kInkling2McuHidden);
        float dot = 0.0f;
        if (uniform_bool(c.down_codes != nullptr)) {
            const int8_t* wc = c.down_codes + static_cast<size_t>(row) * (2u * kInkling2McuHidden);
            const fp16_t* ws = c.down_scales + static_cast<size_t>(row) * ((2u * kInkling2McuHidden) >> 5u);
            ConstGlobalPtr<uint8_t> cg = as_global(reinterpret_cast<const uint8_t*>(wc));
#pragma clang loop unroll(disable)
            for (uint32_t i = tid * 8u; i < 2u * kInkling2McuHidden; i += kInkling2McuThreads * 8u) {
                const uint2 wv = load_nt_u2(cg + i);
                const uint4 xv = *reinterpret_cast<const uint4*>(pair + i);
                const float sc = static_cast<float>(ws[i >> 5u].value);
                float d = 0.0f;
                d = fdot2_bf16(i8x2_to_bf16x2_u32(static_cast<int8_t>(wv.x & 0xFFu),
                                                  static_cast<int8_t>((wv.x >> 8u) & 0xFFu)), xv.x, d);
                d = fdot2_bf16(i8x2_to_bf16x2_u32(static_cast<int8_t>((wv.x >> 16u) & 0xFFu),
                                                  static_cast<int8_t>((wv.x >> 24u) & 0xFFu)), xv.y, d);
                d = fdot2_bf16(i8x2_to_bf16x2_u32(static_cast<int8_t>(wv.y & 0xFFu),
                                                  static_cast<int8_t>((wv.y >> 8u) & 0xFFu)), xv.z, d);
                d = fdot2_bf16(i8x2_to_bf16x2_u32(static_cast<int8_t>((wv.y >> 16u) & 0xFFu),
                                                  static_cast<int8_t>((wv.y >> 24u) & 0xFFu)), xv.w, d);
                dot += d * sc;
            }
        } else {
            const bf16_t* w = c.down + static_cast<size_t>(row) * (2u * kInkling2McuHidden);
            ConstGlobalPtr<uint8_t> wg = as_global(reinterpret_cast<const uint8_t*>(w));
#pragma clang loop unroll(disable)
            for (uint32_t i = tid * 8u; i < 2u * kInkling2McuHidden; i += kInkling2McuThreads * 8u) {
                const uint4 xv = *reinterpret_cast<const uint4*>(pair + i);
                const uint4 wv = load_nt_u4(wg + static_cast<size_t>(i) * 2u);
                dot = fdot2_bf16(wv.x, xv.x, dot);
                dot = fdot2_bf16(wv.y, xv.y, dot);
                dot = fdot2_bf16(wv.z, xv.z, dot);
                dot = fdot2_bf16(wv.w, xv.w, dot);
            }
        }
        const float sum = block_sum_256(dot, s.red, tid);
        if (tid == 0u) {
            args.decode_rank[slot * kInkling2McuGateRank + row] = bf_round(sum);
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid, grid);

    const uint32_t blend_total = uniform_u32(count * 18u);
#pragma clang loop unroll(disable)
    for (uint32_t idx = cta; idx < blend_total; idx += grid) {
        const uint32_t slot = idx / 18u;
        const uint32_t blk = idx - slot * 18u;
        const auto& c = ld.controllers[is_mlp ? 3u : slot];
        if (tid < kInkling2McuGateRank) {
            s.u.rank[tid] = args.decode_rank[slot * kInkling2McuGateRank + tid];
        }
        lds_barrier();
        float sq = 0.0f;
        if (tid < 128u) {
            const uint32_t i = blk * 128u + tid;
            const float gain = c.gain_codes != nullptr
                ? dot64_i8(c.gain_codes + static_cast<size_t>(i) * kInkling2McuGateRank,
                           c.gain_scales + static_cast<size_t>(i) * 2u, s.u.rank)
                : dot64_bf16(c.gain + static_cast<size_t>(i) * kInkling2McuGateRank, s.u.rank);
            const float forget = c.forget_codes != nullptr
                ? dot64_i8(c.forget_codes + static_cast<size_t>(i) * kInkling2McuGateRank,
                           c.forget_scales + static_cast<size_t>(i) * 2u, s.u.rank)
                : dot64_bf16(c.forget + static_cast<size_t>(i) * kInkling2McuGateRank, s.u.rank);
            const float dval = (1.0f - tanhf(forget)) * args.decode_mixed[slot * kInkling2McuHidden + i] +
                               tanhf(gain) * args.decode_message[slot * kInkling2McuHidden + i];
            args.blend_dest[slot * kInkling2McuHidden + i] = dval;
            sq = dval * dval;
        }
        const float bsq = block_sum_128_in_256(sq, s.red, tid);
        if (tid == 0u) {
            args.ctrl->blend_partial_sq[slot][blk] = bsq;
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid, grid);

#pragma clang loop unroll(disable)
    for (uint32_t idx = cta; idx < blend_total; idx += grid) {
        const uint32_t slot = idx / 18u;
        const uint32_t blk = idx - slot * 18u;
        const bf16_t* nw = ld.controllers[is_mlp ? 3u : slot].norm;
        float tot = 0.0f;
#pragma unroll
        for (uint32_t b = 0u; b < 18u; ++b) {
            tot += args.ctrl->blend_partial_sq[slot][b];
        }
        const float inv = rsqrtf(tot / static_cast<float>(kInkling2McuHidden) + args.norm_eps);
        const float* src = args.blend_dest + static_cast<size_t>(slot) * kInkling2McuHidden + blk * 128u;
        bf16_t* dst = out_base + static_cast<size_t>(slot) * kInkling2McuHidden + blk * 128u;
        bf16_t* s_act = reinterpret_cast<bf16_t*>(s.u.exp_y[0]);
        if (tid < 128u) {
            const bf16_t val = to_bf16(src[tid] * inv * bf16_val(nw[blk * 128u + tid]));
            dst[tid] = val;
            if (!is_mlp) s_act[tid] = val;
        }
        if (!is_mlp) {
            lds_barrier();
            if (tid < 32u) {
                const uint16_t* suh = (slot == 0u) ? ld.proj_q.suh : ((slot == 1u) ? ld.proj_k.suh : ld.proj_v.suh);
                quantize_128_vec_suh(s_act, suh + blk * 128u, tid, args.q_codes + idx * 32u, args.q_scales + idx);
            }
            lds_barrier();
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid, grid);
}

__device__ __forceinline__ float dot_bf16_row_warp(
    const bf16_t* w, const bf16_t* x, uint32_t cols, uint32_t lane) {
    float acc = 0.0f;
    ConstGlobalPtr<uint8_t> wg = as_global(reinterpret_cast<const uint8_t*>(w));
    const uint32_t iters = cols >> 8u;
    uint4 w_cur = load_nt_u4(wg + static_cast<size_t>(lane << 3u) * 2u);
    uint4 x_cur = *reinterpret_cast<const uint4*>(x + (lane << 3u));
#pragma clang loop unroll(disable)
    for (uint32_t it = 0u; it < iters; ++it) {
        uint4 w_nxt{};
        uint4 x_nxt{};
        if (it + 1u < iters) {
            const uint32_t noff = ((it + 1u) << 8u) + (lane << 3u);
            w_nxt = load_nt_u4(wg + static_cast<size_t>(noff) * 2u);
            x_nxt = *reinterpret_cast<const uint4*>(x + noff);
        }
        acc = fdot2_bf16(w_cur.x, x_cur.x, acc);
        acc = fdot2_bf16(w_cur.y, x_cur.y, acc);
        acc = fdot2_bf16(w_cur.z, x_cur.z, acc);
        acc = fdot2_bf16(w_cur.w, x_cur.w, acc);
        w_cur = w_nxt;
        x_cur = x_nxt;
    }
#pragma unroll
    for (uint32_t step = 16u; step > 0u; step >>= 1u) {
        acc += __shfl_down(acc, step, 32);
    }
    return acc;
}

__device__ __forceinline__ float dot_i8w32_row_warp(
    const int8_t* codes, const fp16_t* scales, const bf16_t* x, uint32_t cols, uint32_t lane) {
    float acc = 0.0f;
    ConstGlobalPtr<uint8_t> cg = as_global(reinterpret_cast<const uint8_t*>(codes));
    const uint32_t iters = cols >> 8u;
    const uint32_t sl = lane >> 2u;
    uint2 w_cur = load_nt_u2(cg + (lane << 3u));
    uint4 x_cur = *reinterpret_cast<const uint4*>(x + (lane << 3u));
    float s_cur = static_cast<float>(scales[sl].value);
#pragma clang loop unroll(disable)
    for (uint32_t it = 0u; it < iters; ++it) {
        uint2 w_nxt{};
        uint4 x_nxt{};
        float s_nxt = 0.0f;
        if (it + 1u < iters) {
            const uint32_t noff = ((it + 1u) << 8u) + (lane << 3u);
            w_nxt = load_nt_u2(cg + noff);
            x_nxt = *reinterpret_cast<const uint4*>(x + noff);
            s_nxt = static_cast<float>(scales[((it + 1u) << 3u) + sl].value);
        }
        float d = 0.0f;
        d = fdot2_bf16(i8x2_to_bf16x2_u32(static_cast<int8_t>(w_cur.x & 0xFFu),
                                          static_cast<int8_t>((w_cur.x >> 8u) & 0xFFu)), x_cur.x, d);
        d = fdot2_bf16(i8x2_to_bf16x2_u32(static_cast<int8_t>((w_cur.x >> 16u) & 0xFFu),
                                          static_cast<int8_t>((w_cur.x >> 24u) & 0xFFu)), x_cur.y, d);
        d = fdot2_bf16(i8x2_to_bf16x2_u32(static_cast<int8_t>(w_cur.y & 0xFFu),
                                          static_cast<int8_t>((w_cur.y >> 8u) & 0xFFu)), x_cur.z, d);
        d = fdot2_bf16(i8x2_to_bf16x2_u32(static_cast<int8_t>((w_cur.y >> 16u) & 0xFFu),
                                          static_cast<int8_t>((w_cur.y >> 24u) & 0xFFu)), x_cur.w, d);
        acc += d * s_cur;
        w_cur = w_nxt;
        x_cur = x_nxt;
        s_cur = s_nxt;
    }
#pragma unroll
    for (uint32_t step = 16u; step > 0u; step >>= 1u) {
        acc += __shfl_down(acc, step, 32);
    }
    return acc;
}

__device__ __forceinline__ uint32_t attn_split_count(uint32_t length) {
    if (length <= 16u) return 1u;
    const uint32_t sp = (length + 15u) >> 4u;
    return sp < kInkling2McuAttnSplits ? sp : kInkling2McuAttnSplits;
}

}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_inkling2_exl3_decode_backbone(
    const Inkling2McuDecodeArgs* in_args) {
    __shared__ Inkling2McuSharedMem s;
    uint32_t tid = threadIdx.x;
    const uint32_t grid = active_grid();
    if (tid == 0u) {
        const auto* rec = ::shelf::runtime::gpu_mcu::mcu_chain_rec_ptr();
        s.chain_ctr = ::shelf::runtime::gpu_mcu::mcu_chain_valid(rec) ? rec->ctr : nullptr;
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    {
        const uint32_t* src_a = reinterpret_cast<const uint32_t*>(in_args);
        uint32_t* dst_a = reinterpret_cast<uint32_t*>(s.args_buf);
        for (uint32_t i = tid; i < sizeof(Inkling2McuDecodeArgs) / 4u; i += kInkling2McuThreads) {
            dst_a[i] = src_a[i];
        }
    }
    if (tid == 0u) {
        s.base_epoch = __scoped_atomic_load_n(&in_args->ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.cta = blockIdx.x;
        s.block = 0u;
        s.pos = static_cast<int32_t>(in_args->control[1]);
        s.visit_idx = 0u;
        s.phase = 0u;
        s.attn_conv_dst = nullptr;
    }
    lds_barrier();

    const Inkling2McuDecodeArgs& args = *reinterpret_cast<const Inkling2McuDecodeArgs*>(s.args_buf);
    const uint32_t cta = uniform_u32(s.cta);
    const uint32_t step_begin = uniform_u32(args.step_begin);
    const uint32_t step_end = uniform_u32(args.step_end != 0u ? args.step_end : kInkling2McuTotalBackboneSteps);

    if (uniform_bool(step_begin == 0u)) {
        if (uniform_bool(cta == 0u)) {
            const uint32_t tok = args.control[0];
            const bool is_i8 = uniform_bool(args.embed_codes != nullptr);
            float sq = 0.0f;
            const size_t base = static_cast<size_t>(tok) * kInkling2McuHidden;
            const size_t sbase = static_cast<size_t>(tok) * (kInkling2McuHidden >> 5u);
#pragma clang loop unroll(disable)
            for (uint32_t i = tid; i < kInkling2McuHidden; i += kInkling2McuThreads) {
                const float x = is_i8
                    ? (static_cast<float>(args.embed_codes[base + i]) *
                       static_cast<float>(args.embed_scales[sbase + (i >> 5u)].value))
                    : bf16_val(args.embed_bf16[base + i]);
                sq += x * x;
            }
            const float tot = block_sum_256(sq, s.red, tid);
            const float inv = rsqrtf(tot / static_cast<float>(kInkling2McuHidden) + args.norm_eps);
#pragma clang loop unroll(disable)
            for (uint32_t i = tid; i < kInkling2McuHidden; i += kInkling2McuThreads) {
                const float x = is_i8
                    ? (static_cast<float>(args.embed_codes[base + i]) *
                       static_cast<float>(args.embed_scales[sbase + (i >> 5u)].value))
                    : bf16_val(args.embed_bf16[base + i]);
                args.stack[i] = bf_round(x * inv * bf16_val(args.embed_norm[i]));
            }
        }
        grid_barrier(args.ctrl, s.base_epoch, tid, grid);
    } else {
        if (tid == 0u) {
            s.block = args.ctrl->saved_block;
        }
        lds_barrier();
    }

#pragma clang loop unroll(disable)
    for (uint32_t step_idx = step_begin; step_idx < step_end; ++step_idx) {
        asm volatile("" : "+v"(tid));
        const uint32_t is_final = uniform_u32(step_idx == kInkling2McuVisits * 4u ? 1u : 0u);
        const uint32_t visit_idx = uniform_u32(step_idx >> 2u);
        const uint32_t sub = uniform_u32(step_idx & 3u);

        if (is_final == 0u && sub == 0u) {
            if (tid == 0u) s.visit = args.visits[visit_idx];
            lds_barrier();
            {
                const uint32_t* src_l = reinterpret_cast<const uint32_t*>(args.layers + s.visit.physical);
                uint32_t* dst_l = reinterpret_cast<uint32_t*>(s.ld_buf);
                for (uint32_t i = tid; i < sizeof(Inkling2McuLayerDesc) / 4u; i += kInkling2McuThreads) {
                    dst_l[i] = src_l[i];
                }
                const uint32_t* src_s = reinterpret_cast<const uint32_t*>(args.states + s.visit.cache_slot);
                uint32_t* dst_s = reinterpret_cast<uint32_t*>(s.st_buf);
                for (uint32_t i = tid; i < sizeof(Inkling2McuStateDesc) / 4u; i += kInkling2McuThreads) {
                    dst_s[i] = src_s[i];
                }
            }
            lds_barrier();
        }

        const Inkling2McuVisitDesc& v = s.visit;
        const Inkling2McuLayerDesc& ld = *reinterpret_cast<const Inkling2McuLayerDesc*>(s.ld_buf);
        const Inkling2McuStateDesc& st = *reinterpret_cast<const Inkling2McuStateDesc*>(s.st_buf);
        const int32_t pos = static_cast<int32_t>(uniform_u32(static_cast<uint32_t>(s.pos)));

        bool do_mix = false;
        uint32_t mix_count = 0u;
        bool mix_is_mlp = false;
        if (is_final != 0u) {
            do_mix = true;
            mix_count = 1u;
            mix_is_mlp = true;
        } else if (sub == 0u) {
            if (uniform_bool(v.restart != 0u)) {
                if (uniform_bool(cta < 2u)) {
                    const float* src = args.stack + static_cast<size_t>(2u + cta) * kInkling2McuHidden;
                    float* dst = args.bank + static_cast<size_t>(cta) * kInkling2McuHidden;
                    for (uint32_t i = tid; i < kInkling2McuHidden; i += kInkling2McuThreads) dst[i] = src[i];
                }
                if (tid == 0u) s.block = 1u;
                if (uniform_bool(cta == 2u)) {
                    float* dst = args.stack + kInkling2McuHidden;
                    for (uint32_t i = tid; i < kInkling2McuHidden; i += kInkling2McuThreads) dst[i] = args.prelude[i];
                }
                grid_barrier(args.ctrl, s.base_epoch, tid, grid);
            } else if (uniform_bool(v.physical == 6u)) {
                if (uniform_bool(cta == 0u)) {
                    const float* src = args.stack + static_cast<size_t>(s.block) * kInkling2McuHidden;
                    for (uint32_t i = tid; i < kInkling2McuHidden; i += kInkling2McuThreads) args.prelude[i] = src[i];
                }
                grid_barrier(args.ctrl, s.base_epoch, tid, grid);
            }

            const uint32_t count = uniform_u32((v.sliding != 0u && v.pass == 0u) ? 1u : 3u);
            if (uniform_bool(v.physical == 0u)) {
                if (uniform_bool(cta < count)) {
                    float sq = 0.0f;
                    for (uint32_t i = tid; i < kInkling2McuHidden; i += kInkling2McuThreads) {
                        const float x = args.stack[i];
                        sq += x * x;
                    }
                    const float tot = block_sum_256(sq, s.red, tid);
                    const float inv = rsqrtf(tot / static_cast<float>(kInkling2McuHidden) + args.norm_eps);
                    const bf16_t* nw = ld.attn_norm[cta];
                    bf16_t* dst = args.attn + static_cast<size_t>(cta) * kInkling2McuHidden;
                    for (uint32_t i = tid; i < kInkling2McuHidden; i += kInkling2McuThreads) {
                        dst[i] = to_bf16(args.stack[i] * inv * bf16_val(nw[i]));
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, tid, grid);
                const bf16_t* xq = args.attn;
                const bf16_t* xk = (count == 3u) ? (args.attn + kInkling2McuHidden) : xq;
                const bf16_t* xv = (count == 3u) ? (args.attn + 2u * kInkling2McuHidden) : xq;
                const uint32_t warp0 = tid >> 5u;
                const uint32_t lane0 = tid & 31u;
                for (uint32_t gw = cta * 8u + warp0; gw < 54u; gw += grid * 8u) {
                    const uint32_t which = gw / 18u;
                    const uint32_t chunk = gw - which * 18u;
                    const bf16_t* xin = (which == 0u) ? xq : ((which == 1u) ? xk : xv);
                    const uint16_t* suh = (which == 0u) ? ld.proj_q.suh : ((which == 1u) ? ld.proj_k.suh : ld.proj_v.suh);
                    quantize_128_chunk_suh(xin, suh, chunk, lane0, args.q_codes + gw * 32u, args.q_scales + gw);
                }
                grid_barrier(args.ctrl, s.base_epoch, tid, grid);
            } else {
                do_mix = true;
                mix_count = count;
                mix_is_mlp = false;
            }
        } else if (sub == 2u) {
            do_mix = true;
            mix_count = 1u;
            mix_is_mlp = true;
        }

        if (uniform_bool(do_mix)) {
            const bool has_bank = uniform_bool(is_final == 0u && v.pass != 0u);
            const uint32_t mix_tasks = uniform_u32(mix_count * 18u);
            const uint32_t rows_u = uniform_u32(s.block + 1u);
            const uint32_t total_rows = has_bank ? (rows_u + 2u) : rows_u;
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
#pragma clang loop unroll(disable)
            for (uint32_t idx = cta; idx < mix_tasks; idx += grid) {
                const uint32_t j = idx / 18u;
                const uint32_t blk = idx - j * 18u;
                const uint32_t elem_off = blk * 128u + lane * 4u;
                const float* addend = (is_final == 0u && mix_is_mlp && v.starts_block == 0u) ? s.attn_conv_dst : nullptr;
                const float* query = (is_final != 0u) ? args.output_query : (mix_is_mlp ? ld.mlp_query : ld.attn_query[j]);
                const float* msg_q = !has_bank
                    ? nullptr
                    : (mix_is_mlp ? (ld.attn_message + kInkling2McuHidden)
                                  : (j == 0u ? ld.attn_message
                                             : (ld.kv_message + static_cast<size_t>(j - 1u) * kInkling2McuHidden)));
                if (warp < total_rows) {
                    const bool is_bank = (warp >= rows_u);
                    const float* rptr = is_bank
                        ? (args.bank + static_cast<size_t>(warp - rows_u) * kInkling2McuHidden)
                        : (args.stack + static_cast<size_t>(warp) * kInkling2McuHidden);
                    const float* qptr = is_bank ? msg_q : query;
                    float4 xv = *reinterpret_cast<const float4*>(rptr + elem_off);
                    if (!is_bank && addend != nullptr && warp + 1u == rows_u) {
                        const float4 ad = *reinterpret_cast<const float4*>(addend + elem_off);
                        xv.x += ad.x; xv.y += ad.y; xv.z += ad.z; xv.w += ad.w;
                    }
                    const float4 qv = *reinterpret_cast<const float4*>(qptr + elem_off);
                    float dot = xv.x * qv.x + xv.y * qv.y + xv.z * qv.z + xv.w * qv.w;
                    float sq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                        dot += __shfl_down(dot, off, 32);
                        sq += __shfl_down(sq, off, 32);
                    }
                    if (lane == 0u) {
                        args.ctrl->mix_partial[j][2u * warp][blk] = dot;
                        args.ctrl->mix_partial[j][2u * warp + 1u][blk] = sq;
                    }
                }
            }
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);
#pragma clang loop unroll(disable)
            for (uint32_t idx = cta; idx < mix_tasks; idx += grid) {
                const uint32_t j = idx / 18u;
                const uint32_t blk = idx - j * 18u;
                const uint32_t elem_off = blk * 128u + lane * 4u;
                const float* addend = (is_final == 0u && mix_is_mlp && v.starts_block == 0u) ? s.attn_conv_dst : nullptr;
                if (warp < total_rows) {
                    float td = (lane < 18u) ? args.ctrl->mix_partial[j][2u * warp][lane] : 0.0f;
                    float tq = (lane < 18u) ? args.ctrl->mix_partial[j][2u * warp + 1u][lane] : 0.0f;
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                        td += __shfl_down(td, off, 32);
                        tq += __shfl_down(tq, off, 32);
                    }
                    if (lane == 0u) {
                        const float sc = rsqrtf(tq / static_cast<float>(kInkling2McuHidden) + 1e-6f);
                        s.u.mix_red[warp][0] = td * rsqrtf(static_cast<float>(kInkling2McuHidden)) * sc;
                        s.u.mix_red[warp][1] = sc;
                    }
                }
                lds_barrier();
                if (tid == 0u) {
                    float mx = s.u.mix_red[0][0];
                    for (uint32_t r = 1u; r < rows_u; ++r) mx = fmaxf(mx, s.u.mix_red[r][0]);
                    float tot = 0.0f;
                    for (uint32_t r = 0u; r < rows_u; ++r) {
                        s.scores[r] = expf(s.u.mix_red[r][0] - mx);
                        tot += s.scores[r];
                    }
                    for (uint32_t r = 0u; r < rows_u; ++r) {
                        s.scores[r] = (s.scores[r] / tot) * ((args.normalize_values != 0u) ? s.u.mix_red[r][1] : 1.0f);
                    }
                    if (has_bank) {
                        const float b0 = s.u.mix_red[rows_u][0];
                        const float b1 = s.u.mix_red[rows_u + 1u][0];
                        const float bmx = fmaxf(b0, b1);
                        const float e0 = expf(b0 - bmx);
                        const float e1 = expf(b1 - bmx);
                        const float btot = e0 + e1;
                        s.red[16] = (e0 / btot) * s.u.mix_red[rows_u][1];
                        s.red[17] = (e1 / btot) * s.u.mix_red[rows_u + 1u][1];
                    }
                }
                lds_barrier();
                if (warp == 0u) {
                    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma clang loop unroll(disable)
                    for (uint32_t r = 0u; r < rows_u; ++r) {
                        const float wj = s.scores[r];
                        float4 xv = *reinterpret_cast<const float4*>(
                            args.stack + static_cast<size_t>(r) * kInkling2McuHidden + elem_off);
                        if (addend != nullptr && r + 1u == rows_u) {
                            const float4 ad = *reinterpret_cast<const float4*>(addend + elem_off);
                            xv.x += ad.x; xv.y += ad.y; xv.z += ad.z; xv.w += ad.w;
                        }
                        acc.x += wj * xv.x; acc.y += wj * xv.y; acc.z += wj * xv.z; acc.w += wj * xv.w;
                    }
                    *reinterpret_cast<float4*>(args.decode_mixed + static_cast<size_t>(j) * kInkling2McuHidden + elem_off) = acc;
                    float sq_m = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
                    float sq_msg = 0.0f;
                    if (has_bank) {
                        const float bw0 = s.red[16];
                        const float bw1 = s.red[17];
                        const float4 b0 = *reinterpret_cast<const float4*>(args.bank + elem_off);
                        const float4 b1 = *reinterpret_cast<const float4*>(args.bank + kInkling2McuHidden + elem_off);
                        const float4 mv = make_float4(
                            bw0 * b0.x + bw1 * b1.x, bw0 * b0.y + bw1 * b1.y,
                            bw0 * b0.z + bw1 * b1.z, bw0 * b0.w + bw1 * b1.w);
                        *reinterpret_cast<float4*>(args.decode_message + static_cast<size_t>(j) * kInkling2McuHidden + elem_off) = mv;
                        sq_msg = mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
                    }
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                        sq_m += __shfl_down(sq_m, off, 32);
                        sq_msg += __shfl_down(sq_msg, off, 32);
                    }
                    if (lane == 0u) {
                        args.ctrl->mix_partial[j][0][blk] = sq_m;
                        args.ctrl->mix_partial[j][1][blk] = sq_msg;
                    }
                }
                lds_barrier();
            }
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);
#pragma clang loop unroll(disable)
            for (uint32_t idx = cta; idx < mix_tasks; idx += grid) {
                const uint32_t j = idx / 18u;
                const uint32_t blk = idx - j * 18u;
                const uint32_t elem_off = blk * 128u + lane * 4u;
                const bool fuse_qkv = uniform_bool(is_final == 0u && !has_bank && !mix_is_mlp);
                const bool fuse_head = uniform_bool(is_final != 0u);
                bf16_t* s_act = reinterpret_cast<bf16_t*>(s.u.exp_y[0]);
                if (warp == 0u) {
                    float tm = (lane < 18u) ? args.ctrl->mix_partial[j][0][lane] : 0.0f;
                    float tg = (has_bank && lane < 18u) ? args.ctrl->mix_partial[j][1][lane] : 0.0f;
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                        tm += __shfl_xor(tm, off, 32);
                        tg += __shfl_xor(tg, off, 32);
                    }
                    const float4 mv = *reinterpret_cast<const float4*>(
                        args.decode_mixed + static_cast<size_t>(j) * kInkling2McuHidden + elem_off);
                    if (!has_bank) {
                        const bf16_t* norm = fuse_head
                            ? args.final_norm
                            : (mix_is_mlp ? ld.mlp_norm : ld.attn_norm[j]);
                        bf16_t* out = mix_is_mlp ? args.mlp : (args.attn + static_cast<size_t>(j) * kInkling2McuHidden);
                        const float inv = rsqrtf(tm / static_cast<float>(kInkling2McuHidden) + args.norm_eps);
                        const uint2 nw = *reinterpret_cast<const uint2*>(norm + elem_off);
                        uint2 dst;
                        dst.x = static_cast<uint32_t>(to_bf16(mv.x * inv * lo_bf16(nw.x)).data) |
                                (static_cast<uint32_t>(to_bf16(mv.y * inv * hi_bf16(nw.x)).data) << 16u);
                        dst.y = static_cast<uint32_t>(to_bf16(mv.z * inv * lo_bf16(nw.y)).data) |
                                (static_cast<uint32_t>(to_bf16(mv.w * inv * hi_bf16(nw.y)).data) << 16u);
                        if (!fuse_head) *reinterpret_cast<uint2*>(out + elem_off) = dst;
                        if (fuse_qkv || fuse_head) *reinterpret_cast<uint2*>(s_act + lane * 4u) = dst;
                        if (fuse_head && args.meta_h3_cur != nullptr) {
                            float* hp = args.meta_h3_cur + elem_off;
                            hp[0] = mv.x * inv * lo_bf16(nw.x);
                            hp[1] = mv.y * inv * hi_bf16(nw.x);
                            hp[2] = mv.z * inv * lo_bf16(nw.y);
                            hp[3] = mv.w * inv * hi_bf16(nw.y);
                        }
                    } else {
                        const float4 gg = *reinterpret_cast<const float4*>(
                            args.decode_message + static_cast<size_t>(j) * kInkling2McuHidden + elem_off);
                        bf16_t* pair_out = args.decode_pair + static_cast<size_t>(2u * j) * kInkling2McuHidden;
                        const float inv_m = rsqrtf(tm / static_cast<float>(kInkling2McuHidden) + 1e-6f);
                        const float inv_msg = rsqrtf(tg / static_cast<float>(kInkling2McuHidden) + 1e-6f);
                        uint2 p0, p1;
                        p0.x = static_cast<uint32_t>(to_bf16(mv.x * inv_m).data) |
                               (static_cast<uint32_t>(to_bf16(mv.y * inv_m).data) << 16u);
                        p0.y = static_cast<uint32_t>(to_bf16(mv.z * inv_m).data) |
                               (static_cast<uint32_t>(to_bf16(mv.w * inv_m).data) << 16u);
                        p1.x = static_cast<uint32_t>(to_bf16(gg.x * inv_msg).data) |
                               (static_cast<uint32_t>(to_bf16(gg.y * inv_msg).data) << 16u);
                        p1.y = static_cast<uint32_t>(to_bf16(gg.z * inv_msg).data) |
                               (static_cast<uint32_t>(to_bf16(gg.w * inv_msg).data) << 16u);
                        *reinterpret_cast<uint2*>(pair_out + elem_off) = p0;
                        *reinterpret_cast<uint2*>(pair_out + kInkling2McuHidden + elem_off) = p1;
                    }
                }
                if (fuse_head) {
                    lds_barrier();
                    if (warp == 0u) {
                        quantize_128_vec_suh(
                            s_act, args.unembed_suh + blk * 128u, lane,
                            args.head_q_codes + blk * 32u, args.head_q_scales + blk);
                    }
                    lds_barrier();
                } else if (fuse_qkv) {
                    lds_barrier();
                    if (uniform_bool(mix_count == 1u)) {
                        if (warp < 3u) {
                            const uint16_t* suh = (warp == 0u) ? ld.proj_q.suh : ((warp == 1u) ? ld.proj_k.suh : ld.proj_v.suh);
                            const uint32_t gw = warp * 18u + blk;
                            quantize_128_vec_suh(s_act, suh + blk * 128u, lane, args.q_codes + gw * 32u, args.q_scales + gw);
                        }
                    } else if (warp == 0u) {
                        const uint16_t* suh = (j == 0u) ? ld.proj_q.suh : ((j == 1u) ? ld.proj_k.suh : ld.proj_v.suh);
                        quantize_128_vec_suh(s_act, suh + blk * 128u, lane, args.q_codes + idx * 32u, args.q_scales + idx);
                    }
                    lds_barrier();
                }
            }
            if (is_final != 0u) {
                break;
            }
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);
            if (has_bank) {
                controller_unified(
                    ld, args, mix_count, mix_is_mlp,
                    mix_is_mlp ? args.mlp : args.attn, s, cta, grid, tid);
            }
        }

        if (sub == 1u) {
            if (tid == 0u) {
                if (v.starts_block != 0u) s.block += 1u;
                s.attn_conv_dst = (v.starts_block != 0u)
                    ? (args.stack + static_cast<size_t>(s.block) * kInkling2McuHidden)
                    : args.conv_out;
            }
            lds_barrier();
        } else if (sub == 2u) {
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
#pragma clang loop unroll(disable)
            for (uint32_t row = cta; row < kInkling2McuExperts; row += grid) {
                const bf16_t* wr = ld.router + static_cast<size_t>(row) * kInkling2McuHidden;
                ConstGlobalPtr<uint8_t> wg = as_global(reinterpret_cast<const uint8_t*>(wr));
                float acc = 0.0f;
                for (uint32_t vi = tid; vi < kInkling2McuHidden / 8u; vi += kInkling2McuThreads) {
                    const uint4 wv = load_nt_u4(wg + static_cast<size_t>(vi) * 16u);
                    const uint4 xv = *reinterpret_cast<const uint4*>(args.mlp + vi * 8u);
                    acc = fdot2_bf16(wv.x, xv.x, acc);
                    acc = fdot2_bf16(wv.y, xv.y, acc);
                    acc = fdot2_bf16(wv.z, xv.z, acc);
                    acc = fdot2_bf16(wv.w, xv.w, acc);
                }
                const float tot = block_sum_256(acc, s.red, tid);
                if (tid == 0u) args.ctrl->router_logits[row] = tot;
            }
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);

            if (tid < 32u) {
                float k0 = sigmoid_f(args.ctrl->router_logits[lane + 0u]) + ld.router_bias[lane + 0u];
                float k1 = sigmoid_f(args.ctrl->router_logits[lane + 32u]) + ld.router_bias[lane + 32u];
                float k2 = sigmoid_f(args.ctrl->router_logits[lane + 64u]) + ld.router_bias[lane + 64u];
                float k3 = sigmoid_f(args.ctrl->router_logits[lane + 96u]) + ld.router_bias[lane + 96u];
                k0 = isnan(k0) ? -INFINITY : k0;
                k1 = isnan(k1) ? -INFINITY : k1;
                k2 = isnan(k2) ? -INFINITY : k2;
                k3 = isnan(k3) ? -INFINITY : k3;
#pragma clang loop unroll(disable)
                for (uint32_t sl = 0u; sl < kInkling2McuTopK; ++sl) {
                    uint32_t id = kInkling2McuExperts;
                    float best = -INFINITY;
                    auto consider = [&](float kv, uint32_t e) {
                        if (kv > best || (kv == best && e < id)) { best = kv; id = e; }
                    };
                    consider(k0, lane + 0u);
                    consider(k1, lane + 32u);
                    consider(k2, lane + 64u);
                    consider(k3, lane + 96u);
#pragma unroll
                    for (uint32_t step = 16u; step > 0u; step >>= 1u) {
                        const float ok = __shfl_xor(best, step, 32);
                        const uint32_t oi = __shfl_xor(id, step, 32);
                        if (ok > best || (ok == best && oi < id)) { best = ok; id = oi; }
                    }
                    if (id == lane + 0u) k0 = NAN;
                    if (id == lane + 32u) k1 = NAN;
                    if (id == lane + 64u) k2 = NAN;
                    if (id == lane + 96u) k3 = NAN;
                    if (lane == 0u) {
                        const float logit = args.ctrl->router_logits[id];
                        s.red[sl] = fminf(logit, 0.0f) - log1pf(expf(-fabsf(logit)));
                        reinterpret_cast<int32_t*>(s.u.exp_y[0])[sl] = static_cast<int32_t>(id);
                        if (cta == 0u) args.ctrl->sel_expert[sl] = static_cast<int32_t>(id);
                    }
                }
                if (lane == 0u && cta == 0u) {
                    float mx = s.red[0];
                    for (uint32_t sl = 1u; sl < kInkling2McuTopK; ++sl) mx = fmaxf(mx, s.red[sl]);
                    float tot = 0.0f;
                    for (uint32_t sl = 0u; sl < kInkling2McuTopK; ++sl) {
                        s.red[sl] = expf(s.red[sl] - mx);
                        tot += s.red[sl];
                    }
                    for (uint32_t sl = 0u; sl < kInkling2McuTopK; ++sl) {
                        args.ctrl->sel_weight[sl] = s.red[sl] * (args.route_scale / tot);
                    }
                }
            }
            lds_barrier();

            for (uint32_t gw = cta * 8u + warp; gw < kInkling2McuTopK * 18u; gw += grid * 8u) {
                const uint32_t slot = gw / 18u;
                const uint32_t chunk = gw - slot * 18u;
                const uint64_t exp_id = static_cast<uint64_t>(reinterpret_cast<const int32_t*>(s.u.exp_y[0])[slot]);
                const uint16_t* suh = ld.exp_w13.suh + exp_id * ld.exp_w13.k;
                quantize_128_chunk_suh(args.mlp, suh, chunk, lane, args.q_codes + gw * 32u, args.q_scales + gw);
            }
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);
        }

        const uint32_t exl_total = uniform_u32(
            (sub == 0u) ? 120u : ((sub == 1u) ? 108u : ((sub == 2u) ? (144u * 6u) : (144u * 3u))));
#pragma clang loop unroll(disable)
        for (uint32_t task = cta; task < exl_total; task += grid) {
            bool nmajor = true;
            const uint32_t* trellis = nullptr;
            uint32_t nb = 0u, n = 0u, k = 0u, kc0 = 0u, kc1 = 0u, q_slot = 0u;
            float* out128 = nullptr;
            if (sub == 0u) {
                const uint32_t sp = task / 40u;
                const uint32_t idx = task - sp * 40u;
                kc0 = sp * 6u;
                kc1 = kc0 + 6u;
                if (idx < 24u) {
                    trellis = ld.proj_q.trellis; n = ld.proj_q.n; k = ld.proj_q.k; nb = idx; q_slot = 0u;
                } else if (idx < 32u) {
                    trellis = ld.proj_k.trellis; n = ld.proj_k.n; k = ld.proj_k.k; nb = idx - 24u; q_slot = 18u;
                } else {
                    trellis = ld.proj_v.trellis; n = ld.proj_v.n; k = ld.proj_v.k; nb = idx - 32u; q_slot = 36u;
                }
                out128 = args.yprime_split + static_cast<size_t>(sp) * 5120u + idx * 128u;
            } else if (sub == 1u) {
                const uint32_t sp = task / 18u;
                nb = task - sp * 18u;
                kc0 = sp * 4u;
                kc1 = kc0 + 4u;
                trellis = ld.proj_o.trellis; n = ld.proj_o.n; k = ld.proj_o.k; q_slot = 0u;
                out128 = args.yprime_split + static_cast<size_t>(sp) * kInkling2McuHidden + nb * 128u;
            } else if (sub == 2u) {
                nmajor = false;
                const uint32_t sp = task / 144u;
                const uint32_t rem = task - sp * 144u;
                const uint32_t slot = rem / 18u;
                nb = rem - slot * 18u;
                const uint64_t exp_id = static_cast<uint64_t>(args.ctrl->sel_expert[slot]);
                trellis = ld.exp_w13.trellis + exp_id * ld.exp_w13.trellis_stride_u32;
                n = ld.exp_w13.n; k = ld.exp_w13.k; kc0 = sp * 3u; kc1 = kc0 + 3u; q_slot = slot * 18u;
                out128 = args.yprime_split + (static_cast<size_t>(sp) * 144u + rem) * 128u;
            } else {
                nmajor = false;
                const uint32_t sp = task / 144u;
                const uint32_t rem = task - sp * 144u;
                const uint32_t slot = rem / 18u;
                nb = rem - slot * 18u;
                const uint64_t exp_id = static_cast<uint64_t>(args.ctrl->sel_expert[slot]);
                trellis = ld.exp_w2.trellis + exp_id * ld.exp_w2.trellis_stride_u32;
                n = ld.exp_w2.n; k = ld.exp_w2.k; kc0 = sp * 3u; kc1 = kc0 + 3u; q_slot = slot * 9u;
                out128 = args.yprime_split + (static_cast<size_t>(sp) * 144u + rem) * 128u;
            }
            exl3_dot1_rate8(
                nmajor, trellis, nb * 8u,
                args.q_codes + q_slot * 32u, args.q_scales + q_slot,
                n, k, kc0, kc1, out128, tid);
        }

        if (sub == 0u) {
            const uint32_t count = uniform_u32((v.sliding != 0u && v.pass == 0u) ? 1u : 3u);
            const bf16_t* xq = args.attn;
            const bf16_t* xk = (count == 3u) ? (args.attn + kInkling2McuHidden) : xq;
            const bf16_t* xv = (count == 3u) ? (args.attn + 2u * kInkling2McuHidden) : xq;
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            constexpr uint32_t kGateBlocks = kInkling2McuQWidth / 8u;
            constexpr uint32_t kRBlocks = (kInkling2McuQHeads * kInkling2McuDRel) / 8u;
            constexpr uint32_t kSinkBlocks = kInkling2McuQHeads / 8u;
            constexpr uint32_t kTapBlocks = (kInkling2McuKvHeads * kInkling2McuTaps) / 8u;
            const uint32_t aux_total = uniform_u32(
                kGateBlocks + kRBlocks + kSinkBlocks + (v.sliding != 0u ? 0u : (2u * kTapBlocks)));
#pragma clang loop unroll(disable)
            for (uint32_t blk = cta; blk < aux_total; blk += grid) {
                const bf16_t* w_bf = nullptr;
                const bf16_t* x_in = xq;
                float* dst_f = nullptr;
                uint32_t row = 0u;
                bool use_i8 = false;
                if (blk < kGateBlocks) {
                    row = blk * 8u + warp;
                    dst_f = args.gate;
                    if (ld.gate_codes != nullptr) {
                        use_i8 = true;
                    } else {
                        w_bf = ld.gate;
                    }
                } else if (blk < kGateBlocks + kRBlocks) {
                    row = (blk - kGateBlocks) * 8u + warp;
                    w_bf = ld.r;
                    dst_f = args.r;
                } else if (blk < kGateBlocks + kRBlocks + kSinkBlocks) {
                    row = (blk - kGateBlocks - kRBlocks) * 8u + warp;
                    w_bf = ld.sink;
                    dst_f = args.sink;
                } else if (blk < kGateBlocks + kRBlocks + kSinkBlocks + kTapBlocks) {
                    row = (blk - kGateBlocks - kRBlocks - kSinkBlocks) * 8u + warp;
                    w_bf = ld.k_taps;
                    x_in = xk;
                    dst_f = args.k_taps;
                } else {
                    row = (blk - kGateBlocks - kRBlocks - kSinkBlocks - kTapBlocks) * 8u + warp;
                    w_bf = ld.v_taps;
                    x_in = xv;
                    dst_f = args.v_taps;
                }
                const float d = use_i8
                    ? dot_i8w32_row_warp(ld.gate_codes + static_cast<size_t>(row) * kInkling2McuHidden,
                                         ld.gate_scales + static_cast<size_t>(row) * (kInkling2McuHidden >> 5u),
                                         x_in, kInkling2McuHidden, lane)
                    : dot_bf16_row_warp(w_bf + static_cast<size_t>(row) * kInkling2McuHidden,
                                        x_in, kInkling2McuHidden, lane);
                if (lane == 0u) dst_f[row] = bf_round(d);
            }
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);

            constexpr uint32_t kPrepTotal = 43u;
#pragma clang loop unroll(disable)
            for (uint32_t idx = cta; idx < kPrepTotal; idx += grid) {
                if (uniform_bool(idx < 40u)) {
                    const float* p0 = args.yprime_split + idx * 128u;
                    const float* p1 = p0 + 5120u;
                    const float* p2 = p1 + 5120u;
                    if (tid < 128u) s.u.yprime[tid] = p0[tid] + p1[tid] + p2[tid];
                    lds_barrier();
                    if (tid < 32u) {
                        const uint16_t* svh = (idx < 24u)
                            ? (ld.proj_q.svh + idx * 128u)
                            : ((idx < 32u) ? (ld.proj_k.svh + (idx - 24u) * 128u)
                                           : (ld.proj_v.svh + (idx - 32u) * 128u));
                        float rv[4];
                        rotate_out_128_vec(s.u.yprime, svh, rv, tid);
                        s.u.yprime[tid * 4u + 0u] = bf_round(rv[0]);
                        s.u.yprime[tid * 4u + 1u] = bf_round(rv[1]);
                        s.u.yprime[tid * 4u + 2u] = bf_round(rv[2]);
                        s.u.yprime[tid * 4u + 3u] = bf_round(rv[3]);
                    }
                    lds_barrier();
                    if (uniform_bool(idx < 24u)) {
                        const float tau = (v.sliding != 0u)
                            ? 1.0f
                            : (1.0f + args.log_scaling_alpha *
                                          logf(fmaxf(1.0f, (static_cast<float>(pos) + 1.0f) / args.log_scaling_floor)));
                        float x = 0.0f, sc = 0.0f, y = 0.0f;
                        if (tid < 128u) {
                            const uint32_t qidx = idx * kInkling2McuHeadDim + tid;
                            x = s.u.yprime[tid];
                            sc = bf16_val(ld.q_scale[qidx]);
                            y = x * sc;
                        }
                        const float tot = block_sum_128_in_256(y * y, s.red, tid);
                        if (tid < 128u) {
                            const uint32_t qidx = idx * kInkling2McuHeadDim + tid;
                            const float gain = fminf(1.0f, args.qk_clip / (sqrtf(tot) + 1e-6f));
                            args.q[qidx] = bf_round(bf_round(x * sc * gain) * tau);
                        }
                    } else {
                        const bool vpath = (idx >= 32u);
                        const int32_t head = static_cast<int32_t>(vpath ? (idx - 32u) : (idx - 24u));
                        float x = 0.0f;
                        if (tid < 128u) {
                            const int32_t ch = head * static_cast<int32_t>(kInkling2McuHeadDim) + static_cast<int32_t>(tid);
                            const float* dyn = (v.sliding != 0u) ? nullptr : (vpath ? args.v_taps : args.k_taps);
                            x = conv_channel(
                                vpath ? ld.v_conv : ld.k_conv, dyn,
                                vpath ? st.v_conv : st.k_conv,
                                pos, ch, static_cast<int32_t>(kInkling2McuKvWidth),
                                static_cast<int32_t>(kInkling2McuHeadDim), args.kernel_size, s.u.yprime[tid]);
                        }
                        const float tot = block_sum_128_in_256(x * x, s.red, tid);
                        if (uniform_bool(st.k_rot_codes != nullptr)) {
                            if (tid < 128u) {
                                const float gain = vpath
                                    ? rsqrtf(tot / static_cast<float>(kInkling2McuHeadDim) + args.norm_eps)
                                    : fminf(1.0f, args.qk_clip / (sqrtf(tot) + 1e-6f));
                                s.u.yprime[tid] = bf_round(x * gain);
                            }
                            lds_barrier();
                            if (tid < 32u) {
                                float vec[4] = {
                                    s.u.yprime[tid * 4u + 0u], s.u.yprime[tid * 4u + 1u],
                                    s.u.yprime[tid * 4u + 2u], s.u.yprime[tid * 4u + 3u]};
                                const size_t slot =
                                    static_cast<size_t>(head) * static_cast<size_t>(st.capacity) +
                                    static_cast<size_t>(pos % st.capacity);
                                rotg4_128::encode_warp(
                                    vec, tid,
                                    vpath ? rotg4_128::kSaltVO : rotg4_128::kSaltKQ,
                                    (vpath ? st.v_rot_codes : st.k_rot_codes) +
                                        slot * rotg4_128::kCodeU16PerHead,
                                    (vpath ? st.v_rot_scales : st.k_rot_scales) +
                                        slot * rotg4_128::kScaleU16PerHead);
                            }
                        } else if (tid < 128u) {
                            const int32_t ch = head * static_cast<int32_t>(kInkling2McuHeadDim) + static_cast<int32_t>(tid);
                            const float gain = vpath
                                ? rsqrtf(tot / static_cast<float>(kInkling2McuHeadDim) + args.norm_eps)
                                : fminf(1.0f, args.qk_clip / (sqrtf(tot) + 1e-6f));
                            (vpath ? st.value : st.key)[static_cast<size_t>(pos % st.capacity) * kInkling2McuKvWidth + ch] =
                                to_bf16(x * gain);
                        }
                    }
                } else {
                    const float tau = (v.sliding != 0u)
                        ? 1.0f
                        : (1.0f + args.log_scaling_alpha *
                                      logf(fmaxf(1.0f, (static_cast<float>(pos) + 1.0f) / args.log_scaling_floor)));
                    if (tid < 128u) {
                        const uint32_t ridx = (idx - 40u) * 128u + tid;
                        const float x = args.r[ridx];
                        const float sc = bf16_val(ld.r_scale[ridx]);
                        const float y = x * sc;
                        float tot = y * y;
#pragma unroll
                        for (uint32_t step = 8u; step > 0u; step >>= 1u) tot += __shfl_down(tot, step, 16);
                        tot = __shfl(tot, 0, 16);
                        const float gain = fminf(1.0f, args.rel_clip / (sqrtf(tot) + 1e-6f));
                        args.r[ridx] = bf_round(bf_round(x * sc * gain) * tau);
                    }
                }
                lds_barrier();
            }
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);

            const uint32_t length = uniform_u32(
                st.window > 0 ? static_cast<uint32_t>(min(pos + 1, st.window)) : static_cast<uint32_t>(pos + 1));
            const uint32_t splits = uniform_u32(attn_split_count(length));
            const uint32_t attn_total = uniform_u32(kInkling2McuKvHeads * splits);
            const int32_t extent = static_cast<int32_t>(uniform_u32(
                static_cast<uint32_t>((v.sliding != 0u) ? args.window : args.extent)));
            const float scale = rsqrtf(static_cast<float>(kInkling2McuHeadDim));
            const bool use_rotg4 = uniform_bool(st.k_rot_codes != nullptr);
#pragma clang loop unroll(disable)
            for (uint32_t idx = cta; idx < attn_total; idx += grid) {
                const uint32_t kv = idx / splits;
                const uint32_t split = idx - kv * splits;
                const int32_t begin = static_cast<int32_t>(uniform_u32(static_cast<uint32_t>(
                    pos + 1 - static_cast<int32_t>(length) +
                    static_cast<int32_t>((length * split) / splits))));
                const int32_t end = static_cast<int32_t>(uniform_u32(static_cast<uint32_t>(
                    pos + 1 - static_cast<int32_t>(length) +
                    static_cast<int32_t>((length * (split + 1u)) / splits))));
                const uint32_t head0 = kv * 3u;

                if (tid < 3u * kInkling2McuDRel) {
                    const uint32_t rh = tid >> 4u;
                    const uint32_t rd = tid & 15u;
                    s.u.attn_gqa.rel_r[rh][rd] = args.r[(head0 + rh) * kInkling2McuDRel + rd];
                }
                if (tid < 3u) {
                    s.u.attn_gqa.mx[tid] = (split == 0u) ? args.sink[head0 + tid] : -INFINITY;
                    s.u.attn_gqa.denom[tid] = (split == 0u) ? 1.0f : 0.0f;
                }
                if (use_rotg4) {
                    rotg4_128::fill_g4_lut(s.u.attn_gqa.g4_lut, tid);
                    if (warp < 3u) {
                        const float4 qf = *reinterpret_cast<const float4*>(
                            args.q + (head0 + warp) * kInkling2McuHeadDim + lane * 4u);
                        float qv[4] = {qf.x, qf.y, qf.z, qf.w};
                        rotg4_128::rotate_forward_warp(qv, lane, rotg4_128::kSaltKQ);
                        s.u.exp_y[4u + warp][lane * 4u + 0u] = qv[0];
                        s.u.exp_y[4u + warp][lane * 4u + 1u] = qv[1];
                        s.u.exp_y[4u + warp][lane * 4u + 2u] = qv[2];
                        s.u.exp_y[4u + warp][lane * 4u + 3u] = qv[3];
                    }
                }
                lds_barrier();

                float acc[3][4];
#pragma unroll
                for (uint32_t h = 0u; h < 3u; ++h) {
                    acc[h][0] = 0.0f;
                    acc[h][1] = 0.0f;
                    acc[h][2] = 0.0f;
                    acc[h][3] = 0.0f;
                }

                int32_t base_mod = begin % st.capacity;
                uint32_t buf = 0u;

                if (use_rotg4) {
                    float q_rot[3][4];
#pragma unroll
                    for (uint32_t h = 0u; h < 3u; ++h) {
                        q_rot[h][0] = s.u.exp_y[4u + h][lane * 4u + 0u];
                        q_rot[h][1] = s.u.exp_y[4u + h][lane * 4u + 1u];
                        q_rot[h][2] = s.u.exp_y[4u + h][lane * 4u + 2u];
                        q_rot[h][3] = s.u.exp_y[4u + h][lane * 4u + 3u];
                    }
                    const uint32_t g4_grp = lane >> 3u;
                    const size_t head_slot_base = static_cast<size_t>(uniform_u32(kv)) *
                                                  static_cast<size_t>(uniform_u32(static_cast<uint32_t>(st.capacity)));
#pragma clang loop unroll(disable)
                    for (int32_t base = begin; base < end; base += 64) {
                        const int32_t count_t = min(64, end - base);
                        const bool has_rel = uniform_bool((pos - (base + count_t - 1)) < extent);
#pragma clang loop unroll(disable)
                        for (uint32_t half_t = 0u; half_t < 2u; ++half_t) {
                            const int32_t j_off = static_cast<int32_t>(half_t * 32u);
                            uint16_t kc[4];
                            uint2 khdr[4];
#pragma unroll
                            for (uint32_t m = 0u; m < 4u; ++m) {
                                const int32_t j = j_off + static_cast<int32_t>(warp + m * 8u);
                                int32_t p = base_mod + (j < count_t ? j : 0);
                                if (p >= st.capacity) p -= st.capacity;
                                const size_t slot = head_slot_base + static_cast<size_t>(p);
                                kc[m] = st.k_rot_codes[slot * rotg4_128::kCodeU16PerHead + lane];
                                khdr[m] = *reinterpret_cast<const uint2*>(
                                    st.k_rot_scales + slot * rotg4_128::kScaleU16PerHead);
                            }
#pragma unroll
                            for (uint32_t m = 0u; m < 4u; ++m) {
                                float kd[4];
                                rotg4_128::decode4_with_lut(kc[m], khdr[m], g4_grp, s.u.attn_gqa.g4_lut, kd);
                                float d0 = q_rot[0][0] * kd[0] + q_rot[0][1] * kd[1] +
                                           q_rot[0][2] * kd[2] + q_rot[0][3] * kd[3];
                                float d1 = q_rot[1][0] * kd[0] + q_rot[1][1] * kd[1] +
                                           q_rot[1][2] * kd[2] + q_rot[1][3] * kd[3];
                                float d2 = q_rot[2][0] * kd[0] + q_rot[2][1] * kd[1] +
                                           q_rot[2][2] * kd[2] + q_rot[2][3] * kd[3];
#pragma unroll
                                for (uint32_t step = 16u; step > 0u; step >>= 1u) {
                                    d0 += __shfl_down(d0, step, 32);
                                    d1 += __shfl_down(d1, step, 32);
                                    d2 += __shfl_down(d2, step, 32);
                                }
                                const int32_t j = j_off + static_cast<int32_t>(warp + m * 8u);
                                if (lane == 0u && j < count_t) {
                                    s.u.attn_gqa.w[buf][0][j] = d0 * scale;
                                    s.u.attn_gqa.w[buf][1][j] = d1 * scale;
                                    s.u.attn_gqa.w[buf][2][j] = d2 * scale;
                                }
                            }
                        }
                        lds_barrier();

                        if (warp < 3u) {
                            const bool valid0 = static_cast<int32_t>(lane) < count_t;
                            const bool valid1 = static_cast<int32_t>(lane + 32u) < count_t;
                            float w0 = -INFINITY;
                            float w1 = -INFINITY;
                            if (valid0) {
                                w0 = s.u.attn_gqa.w[buf][warp][lane];
                                if (has_rel) {
                                    const int32_t lag = pos - (base + static_cast<int32_t>(lane));
                                    if (lag < extent) {
                                        float rel_sum = 0.0f;
#pragma unroll
                                        for (uint32_t rd = 0u; rd < kInkling2McuDRel; ++rd) {
                                            rel_sum += s.u.attn_gqa.rel_r[warp][rd] *
                                                       bf16_val(ld.relative[rd * static_cast<uint32_t>(extent) +
                                                                            static_cast<uint32_t>(lag)]);
                                        }
                                        w0 += bf_round(rel_sum);
                                    }
                                }
                            }
                            if (valid1) {
                                w1 = s.u.attn_gqa.w[buf][warp][lane + 32u];
                                if (has_rel) {
                                    const int32_t lag = pos - (base + static_cast<int32_t>(lane + 32u));
                                    if (lag < extent) {
                                        float rel_sum = 0.0f;
#pragma unroll
                                        for (uint32_t rd = 0u; rd < kInkling2McuDRel; ++rd) {
                                            rel_sum += s.u.attn_gqa.rel_r[warp][rd] *
                                                       bf16_val(ld.relative[rd * static_cast<uint32_t>(extent) +
                                                                            static_cast<uint32_t>(lag)]);
                                        }
                                        w1 += bf_round(rel_sum);
                                    }
                                }
                            }
                            const float cur_mx = s.u.attn_gqa.mx[warp];
                            float next = fmaxf(cur_mx, fmaxf(w0, w1));
#pragma unroll
                            for (uint32_t step = 16u; step > 0u; step >>= 1u) {
                                next = fmaxf(next, __shfl_xor(next, step, 32));
                            }
                            const float ew0 = valid0 ? expf(w0 - next) : 0.0f;
                            const float ew1 = valid1 ? expf(w1 - next) : 0.0f;
                            s.u.attn_gqa.w[buf][warp][lane] = ew0;
                            s.u.attn_gqa.w[buf][warp][lane + 32u] = ew1;
                            float sum_ew = ew0 + ew1;
#pragma unroll
                            for (uint32_t step = 16u; step > 0u; step >>= 1u) {
                                sum_ew += __shfl_xor(sum_ew, step, 32);
                            }
                            if (lane == 0u) {
                                const float prev = expf(cur_mx - next);
                                s.u.attn_gqa.prev[warp] = prev;
                                s.u.attn_gqa.denom[warp] = s.u.attn_gqa.denom[warp] * prev + sum_ew;
                                s.u.attn_gqa.mx[warp] = next;
                            }
                        }
                        lds_barrier();

                        {
#pragma unroll
                            for (uint32_t h = 0u; h < 3u; ++h) {
                                const float psc = s.u.attn_gqa.prev[h];
                                acc[h][0] *= psc;
                                acc[h][1] *= psc;
                                acc[h][2] *= psc;
                                acc[h][3] *= psc;
                            }
#pragma clang loop unroll(disable)
                            for (uint32_t half_t = 0u; half_t < 2u; ++half_t) {
                                const uint32_t j_off = half_t * 32u;
                                uint16_t vc[4];
                                uint2 vhdr[4];
#pragma unroll
                                for (uint32_t m = 0u; m < 4u; ++m) {
                                    const int32_t j = static_cast<int32_t>(j_off + warp + m * 8u);
                                    int32_t p = base_mod + (j < count_t ? j : 0);
                                    if (p >= st.capacity) p -= st.capacity;
                                    const size_t slot = head_slot_base + static_cast<size_t>(p);
                                    vc[m] = st.v_rot_codes[slot * rotg4_128::kCodeU16PerHead + lane];
                                    vhdr[m] = *reinterpret_cast<const uint2*>(
                                        st.v_rot_scales + slot * rotg4_128::kScaleU16PerHead);
                                }
#pragma unroll
                                for (uint32_t m = 0u; m < 4u; ++m) {
                                    const uint32_t j = j_off + warp + m * 8u;
                                    float vd[4];
                                    rotg4_128::decode4_with_lut(vc[m], vhdr[m], g4_grp, s.u.attn_gqa.g4_lut, vd);
#pragma unroll
                                    for (uint32_t h = 0u; h < 3u; ++h) {
                                        const float wt = s.u.attn_gqa.w[buf][h][j];
                                        acc[h][0] += wt * vd[0];
                                        acc[h][1] += wt * vd[1];
                                        acc[h][2] += wt * vd[2];
                                        acc[h][3] += wt * vd[3];
                                    }
                                }
                            }
                        }
                        base_mod += 64;
                        if (base_mod >= st.capacity) base_mod -= st.capacity;
                        buf ^= 1u;
                    }
                } else {
                    uint2 q_pk[3];
#pragma unroll
                    for (uint32_t h = 0u; h < 3u; ++h) {
                        const float4 qf = *reinterpret_cast<const float4*>(
                            args.q + (head0 + h) * kInkling2McuHeadDim + lane * 4u);
                        q_pk[h].x = static_cast<uint32_t>(to_bf16(qf.x).data) |
                                    (static_cast<uint32_t>(to_bf16(qf.y).data) << 16u);
                        q_pk[h].y = static_cast<uint32_t>(to_bf16(qf.z).data) |
                                    (static_cast<uint32_t>(to_bf16(qf.w).data) << 16u);
                    }
#pragma clang loop unroll(disable)
                    for (int32_t base = begin; base < end; base += 32) {
                        const int32_t count_t = min(32, end - base);
                        const bool has_rel = uniform_bool((pos - (base + count_t - 1)) < extent);

                        {
                            uint2 kv_vec[4];
#pragma unroll
                            for (uint32_t m = 0u; m < 4u; ++m) {
                                const int32_t j = static_cast<int32_t>(warp + m * 8u);
                                int32_t p = base_mod + (j < count_t ? j : 0);
                                if (p >= st.capacity) p -= st.capacity;
                                kv_vec[m] = *reinterpret_cast<const uint2*>(
                                    st.key + (static_cast<size_t>(p) * kInkling2McuKvHeads + kv) * kInkling2McuHeadDim + lane * 4u);
                            }
#pragma unroll
                            for (uint32_t m = 0u; m < 4u; ++m) {
                                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
                                d0 = fdot2_bf16(q_pk[0].x, kv_vec[m].x, d0);
                                d0 = fdot2_bf16(q_pk[0].y, kv_vec[m].y, d0);
                                d1 = fdot2_bf16(q_pk[1].x, kv_vec[m].x, d1);
                                d1 = fdot2_bf16(q_pk[1].y, kv_vec[m].y, d1);
                                d2 = fdot2_bf16(q_pk[2].x, kv_vec[m].x, d2);
                                d2 = fdot2_bf16(q_pk[2].y, kv_vec[m].y, d2);
#pragma unroll
                                for (uint32_t step = 16u; step > 0u; step >>= 1u) {
                                    d0 += __shfl_down(d0, step, 32);
                                    d1 += __shfl_down(d1, step, 32);
                                    d2 += __shfl_down(d2, step, 32);
                                }
                                const int32_t j = static_cast<int32_t>(warp + m * 8u);
                                if (lane == 0u && j < count_t) {
                                    s.u.attn_gqa.w[buf][0][j] = d0 * scale;
                                    s.u.attn_gqa.w[buf][1][j] = d1 * scale;
                                    s.u.attn_gqa.w[buf][2][j] = d2 * scale;
                                }
                            }
                        }
                        lds_barrier();

                        if (warp < 3u) {
                            const bool valid = static_cast<int32_t>(lane) < count_t;
                            float w_val = -INFINITY;
                            if (valid) {
                                w_val = s.u.attn_gqa.w[buf][warp][lane];
                                if (has_rel) {
                                    const int32_t lag = pos - (base + static_cast<int32_t>(lane));
                                    if (lag < extent) {
                                        float rel_sum = 0.0f;
#pragma unroll
                                        for (uint32_t rd = 0u; rd < kInkling2McuDRel; ++rd) {
                                            rel_sum += s.u.attn_gqa.rel_r[warp][rd] *
                                                       bf16_val(ld.relative[rd * static_cast<uint32_t>(extent) +
                                                                            static_cast<uint32_t>(lag)]);
                                        }
                                        w_val += bf_round(rel_sum);
                                    }
                                }
                            }
                            const float cur_mx = s.u.attn_gqa.mx[warp];
                            float next = fmaxf(cur_mx, w_val);
#pragma unroll
                            for (uint32_t step = 16u; step > 0u; step >>= 1u) {
                                next = fmaxf(next, __shfl_xor(next, step, 32));
                            }
                            const float ew = valid ? expf(w_val - next) : 0.0f;
                            s.u.attn_gqa.w[buf][warp][lane] = ew;
                            float sum_ew = ew;
#pragma unroll
                            for (uint32_t step = 16u; step > 0u; step >>= 1u) {
                                sum_ew += __shfl_xor(sum_ew, step, 32);
                            }
                            if (lane == 0u) {
                                const float prev = expf(cur_mx - next);
                                s.u.attn_gqa.prev[warp] = prev;
                                s.u.attn_gqa.denom[warp] = s.u.attn_gqa.denom[warp] * prev + sum_ew;
                                s.u.attn_gqa.mx[warp] = next;
                            }
                        }
                        lds_barrier();

                        {
#pragma unroll
                            for (uint32_t h = 0u; h < 3u; ++h) {
                                const float psc = s.u.attn_gqa.prev[h];
                                acc[h][0] *= psc;
                                acc[h][1] *= psc;
                                acc[h][2] *= psc;
                                acc[h][3] *= psc;
                            }
                            uint2 vv[4];
#pragma unroll
                            for (uint32_t m = 0u; m < 4u; ++m) {
                                const int32_t j = static_cast<int32_t>(warp + m * 8u);
                                int32_t p = base_mod + (j < count_t ? j : 0);
                                if (p >= st.capacity) p -= st.capacity;
                                vv[m] = *reinterpret_cast<const uint2*>(
                                    st.value + (static_cast<size_t>(p) * kInkling2McuKvHeads + kv) * kInkling2McuHeadDim + lane * 4u);
                            }
#pragma unroll
                            for (uint32_t m = 0u; m < 4u; ++m) {
                                const uint32_t j = warp + m * 8u;
                                const float v0 = lo_bf16(vv[m].x);
                                const float v1 = hi_bf16(vv[m].x);
                                const float v2 = lo_bf16(vv[m].y);
                                const float v3 = hi_bf16(vv[m].y);
#pragma unroll
                                for (uint32_t h = 0u; h < 3u; ++h) {
                                    const float wt = s.u.attn_gqa.w[buf][h][j];
                                    acc[h][0] += wt * v0;
                                    acc[h][1] += wt * v1;
                                    acc[h][2] += wt * v2;
                                    acc[h][3] += wt * v3;
                                }
                            }
                        }
                        base_mod += 32;
                        if (base_mod >= st.capacity) base_mod -= st.capacity;
                        buf ^= 1u;
                    }
                }

                lds_barrier();
                if (tid < 3u) {
                    s.red[tid] = s.u.attn_gqa.mx[tid];
                    s.red[3u + tid] = s.u.attn_gqa.denom[tid];
                }
                lds_barrier();

#pragma unroll
                for (uint32_t h = 0u; h < 3u; ++h) {
                    const uint32_t off4 = lane * 4u;
                    s.u.exp_y[warp][off4 + 0u] = acc[h][0];
                    s.u.exp_y[warp][off4 + 1u] = acc[h][1];
                    s.u.exp_y[warp][off4 + 2u] = acc[h][2];
                    s.u.exp_y[warp][off4 + 3u] = acc[h][3];
                    lds_barrier();
                    float res = 0.0f;
                    if (tid < 128u) {
#pragma unroll
                        for (uint32_t w_i = 0u; w_i < 8u; ++w_i) {
                            res += s.u.exp_y[w_i][tid];
                        }
                    }
                    const uint32_t head = head0 + h;
                    if (splits == 1u) {
                        lds_barrier();
                        if (use_rotg4) {
                            if (tid < 128u) s.u.exp_y[1][tid] = res;
                            lds_barrier();
                            bf16_t* s_act = reinterpret_cast<bf16_t*>(s.u.exp_y[0]);
                            if (warp == 0u) {
                                float ov[4] = {
                                    s.u.exp_y[1][lane * 4u + 0u], s.u.exp_y[1][lane * 4u + 1u],
                                    s.u.exp_y[1][lane * 4u + 2u], s.u.exp_y[1][lane * 4u + 3u]};
                                rotg4_128::rotate_inverse_warp(ov, lane, rotg4_128::kSaltVO);
                                const float inv_d = 1.0f / s.red[3u + h];
                                const uint32_t base_g = head * kInkling2McuHeadDim + lane * 4u;
                                s_act[lane * 4u + 0u] = to_bf16(ov[0] * inv_d * sigmoid_f(args.gate[base_g + 0u]));
                                s_act[lane * 4u + 1u] = to_bf16(ov[1] * inv_d * sigmoid_f(args.gate[base_g + 1u]));
                                s_act[lane * 4u + 2u] = to_bf16(ov[2] * inv_d * sigmoid_f(args.gate[base_g + 2u]));
                                s_act[lane * 4u + 3u] = to_bf16(ov[3] * inv_d * sigmoid_f(args.gate[base_g + 3u]));
                                quantize_128_vec_suh(
                                    s_act, ld.proj_o.suh + head * 128u, lane,
                                    args.q_codes + head * 32u, args.q_scales + head);
                            }
                        } else {
                            bf16_t* s_act = reinterpret_cast<bf16_t*>(s.u.exp_y[0]);
                            if (tid < 128u) {
                                const uint32_t goff = head * kInkling2McuHeadDim + tid;
                                s_act[tid] = to_bf16(res * (1.0f / s.red[3u + h]) * sigmoid_f(args.gate[goff]));
                            }
                            lds_barrier();
                            if (warp == 0u) {
                                quantize_128_vec_suh(
                                    s_act, ld.proj_o.suh + head * 128u, lane,
                                    args.q_codes + head * 32u, args.q_scales + head);
                            }
                        }
                    } else if (tid < 128u) {
                        float* partial = args.attention_partial +
                                         (head * kInkling2McuAttnSplits + split) * (kInkling2McuHeadDim + 2u);
                        partial[tid] = res;
                        if (tid == 0u) {
                            partial[kInkling2McuHeadDim] = s.red[h];
                            partial[kInkling2McuHeadDim + 1u] = s.red[3u + h];
                        }
                    }
                    lds_barrier();
                }
            }
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);

            if (splits > 1u) {
#pragma clang loop unroll(disable)
                for (uint32_t head = cta; head < kInkling2McuQHeads; head += grid) {
                    const float* partial = args.attention_partial + head * kInkling2McuAttnSplits * (kInkling2McuHeadDim + 2u);
                    constexpr uint32_t stride = kInkling2McuHeadDim + 2u;
                    if (tid < splits) {
                        float mx = partial[kInkling2McuHeadDim];
                        for (uint32_t sp = 1u; sp < splits; ++sp) mx = fmaxf(mx, partial[sp * stride + kInkling2McuHeadDim]);
                        s.u.attn_weights[tid] = expf(partial[tid * stride + kInkling2McuHeadDim] - mx);
                    }
                    lds_barrier();
                    bf16_t* s_act = reinterpret_cast<bf16_t*>(s.u.exp_y[1]);
                    if (use_rotg4) {
                        if (tid < 128u) {
                            float res = 0.0f;
                            float den = 0.0f;
                            for (uint32_t sp = 0u; sp < splits; ++sp) {
                                res += s.u.attn_weights[sp] * partial[sp * stride + tid];
                                den += s.u.attn_weights[sp] * partial[sp * stride + kInkling2McuHeadDim + 1u];
                            }
                            s.u.exp_y[2][tid] = res;
                            if (tid == 0u) s.red[0] = 1.0f / den;
                        }
                        lds_barrier();
                        if (warp == 0u) {
                            float ov[4] = {
                                s.u.exp_y[2][lane * 4u + 0u], s.u.exp_y[2][lane * 4u + 1u],
                                s.u.exp_y[2][lane * 4u + 2u], s.u.exp_y[2][lane * 4u + 3u]};
                            rotg4_128::rotate_inverse_warp(ov, lane, rotg4_128::kSaltVO);
                            const float inv_d = s.red[0];
                            const uint32_t base_g = head * kInkling2McuHeadDim + lane * 4u;
                            s_act[lane * 4u + 0u] = to_bf16(ov[0] * inv_d * sigmoid_f(args.gate[base_g + 0u]));
                            s_act[lane * 4u + 1u] = to_bf16(ov[1] * inv_d * sigmoid_f(args.gate[base_g + 1u]));
                            s_act[lane * 4u + 2u] = to_bf16(ov[2] * inv_d * sigmoid_f(args.gate[base_g + 2u]));
                            s_act[lane * 4u + 3u] = to_bf16(ov[3] * inv_d * sigmoid_f(args.gate[base_g + 3u]));
                            quantize_128_vec_suh(
                                s_act, ld.proj_o.suh + head * 128u, lane,
                                args.q_codes + head * 32u, args.q_scales + head);
                        }
                    } else {
                        if (tid < 128u) {
                            float res = 0.0f;
                            float den = 0.0f;
                            for (uint32_t sp = 0u; sp < splits; ++sp) {
                                res += s.u.attn_weights[sp] * partial[sp * stride + tid];
                                den += s.u.attn_weights[sp] * partial[sp * stride + kInkling2McuHeadDim + 1u];
                            }
                            const uint32_t off = head * kInkling2McuHeadDim + tid;
                            s_act[tid] = to_bf16(res * (1.0f / den) * sigmoid_f(args.gate[off]));
                        }
                        lds_barrier();
                        if (warp == 0u) {
                            quantize_128_vec_suh(
                                s_act, ld.proj_o.suh + head * 128u, lane,
                                args.q_codes + head * 32u, args.q_scales + head);
                        }
                    }
                    lds_barrier();
                }
                grid_barrier(args.ctrl, s.base_epoch, tid, grid);
            }
        } else if (sub == 1u) {
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);
#pragma clang loop unroll(disable)
            for (uint32_t nb = cta; nb < 18u; nb += grid) {
                if (tid < 128u) {
                    float sum = 0.0f;
#pragma unroll
                    for (uint32_t sp = 0u; sp < 6u; ++sp) {
                        sum += args.yprime_split[sp * kInkling2McuHidden + nb * 128u + tid];
                    }
                    s.u.yprime[tid] = sum;
                }
                lds_barrier();
                if (tid < 32u) {
                    float rv[4];
                    rotate_out_128_vec(s.u.yprime, ld.proj_o.svh + nb * 128u, rv, tid);
                    float* out_dst = s.attn_conv_dst;
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const int32_t ch = static_cast<int32_t>(nb * 128u + tid * 4u + j);
                        out_dst[ch] = bf_round(0.0f + conv_channel(
                            ld.attn_conv, nullptr, st.attn_conv, pos, ch,
                            static_cast<int32_t>(kInkling2McuHidden), 0, args.kernel_size, bf_round(rv[j])));
                    }
                }
                lds_barrier();
            }
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);
        } else if (sub == 2u) {
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);
#pragma clang loop unroll(disable)
            for (uint32_t task = cta; task < kInkling2McuTopK * 9u; task += grid) {
                const uint32_t slot = task / 9u;
                const uint32_t chunk = task - slot * 9u;
                const uint64_t exp_id = static_cast<uint64_t>(args.ctrl->sel_expert[slot]);
                const uint32_t half = tid >> 7u;
                const uint32_t ltid = tid & 127u;
                const uint32_t rem = slot * 18u + chunk * 2u + half;
                float sum = 0.0f;
#pragma unroll
                for (uint32_t sp = 0u; sp < 6u; ++sp) {
                    sum += args.yprime_split[(static_cast<size_t>(sp) * 144u + rem) * 128u + ltid];
                }
                s.u.exp_y[half][ltid] = sum;
                lds_barrier();
                const uint32_t warp = tid >> 5u;
                const uint32_t lane = tid & 31u;
                if (warp < 2u) {
                    const uint16_t* svh = ld.exp_w13.svh + exp_id * ld.exp_w13.n + (chunk * 2u + warp) * 128u;
                    float rv[4];
                    rotate_out_128_vec(s.u.exp_y[warp], svh, rv, lane);
                    const float gain = args.ctrl->sel_weight[slot];
                    uint32_t packed = 0u;
#pragma unroll
                    for (uint32_t pair = 0u; pair < 2u; ++pair) {
                        const float g = bf_round(rv[2u * pair]);
                        const float u = bf_round(rv[2u * pair + 1u]);
                        const bf16_t val = to_bf16(soft_cap(g, args.gate_softcap) * sigmoid_f(g) *
                                                   soft_cap(u, args.up_softcap) * gain);
                        packed |= static_cast<uint32_t>(val.data) << (16u * pair);
                    }
                    reinterpret_cast<uint32_t*>(s.u.exp_y[2])[warp * 32u + lane] = packed;
                }
                lds_barrier();
                if (warp == 0u) {
                    const bf16_t* s_act = reinterpret_cast<const bf16_t*>(s.u.exp_y[2]);
                    const uint16_t* suh2 = ld.exp_w2.suh + exp_id * ld.exp_w2.k + chunk * 128u;
                    quantize_128_vec_suh(s_act, suh2, lane, args.q_codes + task * 32u, args.q_scales + task);
                }
                lds_barrier();
            }
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);
        } else {
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);
#pragma clang loop unroll(disable)
            for (uint32_t nb = cta; nb < 18u; nb += grid) {
                const uint32_t warp = tid >> 5u;
                const uint32_t lane = tid & 31u;
                const uint32_t rem = warp * 18u + nb;
                const uint64_t exp_id = static_cast<uint64_t>(args.ctrl->sel_expert[warp]);
                float rv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (uint32_t sp = 0u; sp < 3u; ++sp) {
                    const float4 fp = *reinterpret_cast<const float4*>(
                        args.yprime_split + (static_cast<size_t>(sp) * 144u + rem) * 128u + lane * 4u);
                    rv[0] += fp.x;
                    rv[1] += fp.y;
                    rv[2] += fp.z;
                    rv[3] += fp.w;
                }
                ::shelf::kernel::exl3_detail::fwht128(rv[0], rv[1], rv[2], rv[3], lane);
                const uint16_t* svh = ld.exp_w2.svh + exp_id * ld.exp_w2.n + nb * 128u + lane * 4u;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    s.u.exp_y[warp][lane * 4u + j] = bf_round((rv[j] * kInvSqrt128) * f16_to_f32(svh[j]));
                }
                lds_barrier();
                if (tid < 128u) {
                    const uint32_t ch = nb * 128u + tid;
                    float sum = 0.0f;
#pragma unroll
                    for (uint32_t sl = 0u; sl < kInkling2McuTopK; ++sl) {
                        sum += s.u.exp_y[sl][tid];
                    }
                    const float res = conv_channel(
                        ld.mlp_conv, nullptr, st.mlp_conv, pos, static_cast<int32_t>(ch),
                        static_cast<int32_t>(kInkling2McuHidden), 0, args.kernel_size, bf_round(sum));
                    float* dst = args.stack + static_cast<size_t>(s.block) * kInkling2McuHidden;
                    const float* residual = (v.starts_block != 0u) ? nullptr : dst;
                    dst[ch] = bf_round((residual != nullptr ? residual[ch] : 0.0f) +
                                       s.attn_conv_dst[ch] + res);
                }
                lds_barrier();
            }
            grid_barrier(args.ctrl, s.base_epoch, tid, grid);
            if (uniform_bool(visit_idx == kInkling2McuMidTapVisit0 && args.meta_v22_cur != nullptr)) {
                if (uniform_bool(cta == 0u)) {
                    const float* src = args.stack + static_cast<size_t>(s.block) * kInkling2McuHidden;
                    for (uint32_t i = tid; i < kInkling2McuHidden; i += kInkling2McuThreads) {
                        args.meta_v22_cur[i] = src[i];
                    }
                }
            } else if (uniform_bool(visit_idx == kInkling2McuMidTapVisit1 && args.meta_v40_cur != nullptr)) {
                if (uniform_bool(cta == 0u)) {
                    const float* src = args.stack + static_cast<size_t>(s.block) * kInkling2McuHidden;
                    for (uint32_t i = tid; i < kInkling2McuHidden; i += kInkling2McuThreads) {
                        args.meta_v40_cur[i] = src[i];
                    }
                }
            }
        }
    }

    if (cta == 0u && tid == 0u) {
        args.ctrl->saved_block = s.block;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid == 0u && s.chain_ctr != nullptr) {
        __hip_atomic_fetch_add(s.chain_ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

template <bool kArgmaxOnly>
__device__ __forceinline__ void lm_head_exl3_rate12_body(const Inkling2McuLmHeadArgs& a) {
    using namespace ::shelf::kernel::exl3_detail::mul24;
    __shared__ uint32_t s_qc[18u * 32u];
    __shared__ float s_qs[18u];
    __shared__ float s_yprime[128u];

    uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;

    for (uint32_t i = tid; i < 18u * 32u; i += 256u) {
        s_qc[i] = a.q_codes[i];
    }
    if (tid < 18u) {
        s_qs[tid] = a.q_scales[tid];
    }
    lds_barrier();

    const uint32_t total_nb = uniform_u32(a.vocab >> 7u);
    const uint32_t stride_nb = active_grid();
    const uint32_t k_tiles_total = 18u * 8u;
    constexpr uint32_t kWords = 48u;
    const float grid_step = ::shelf::quantization::exl3::kExl3Int8GridStep;

    float best_v = -INFINITY;
    int32_t best_id = INT32_MAX;
    float sec_v = -INFINITY;
    int32_t sec_id = INT32_MAX;
    bool saw_nonfinite = false;
    const bool track_ent = (a.block_z != nullptr && a.block_s != nullptr);
    const bool track_top = kArgmaxOnly || track_ent;
    float ent_m = -INFINITY;
    float ent_z = 0.0f;
    float ent_s = 0.0f;

    for (uint32_t nb = uniform_u32(blockIdx.x); nb < total_nb; nb += stride_nb) {
        const uint32_t local_nt = nb * 8u + warp;
        const uint64_t base_tile = static_cast<uint64_t>(local_nt) * k_tiles_total;
        ConstGlobalPtr<uint32_t> wp = as_global(a.trellis) + base_tile * kWords + lane;

        float acc = 0.0f;
        uint32_t c0 = load_nt_u32(wp + 0u);
        uint32_t c1 = load_nt_u32(wp + 32u);
        uint32_t c2 = load_nt_u32(wp + 64u);
        wp += 96u;
#pragma clang loop unroll(disable)
        for (uint32_t kc = 0u; kc < 18u; ++kc) {
            const uint32_t qw = s_qc[kc * 32u + lane];
            int32_t acci = 0;
#pragma unroll
            for (uint32_t pair = 0u; pair < 4u; ++pair) {
                const bool has_next = (pair < 3u) || (kc + 1u < 18u);
                uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
                if (has_next) {
                    n0 = load_nt_u32(wp + 0u);
                    n1 = load_nt_u32(wp + 32u);
                    n2 = load_nt_u32(wp + 64u);
                    wp += 96u;
                }
                const fast_i32x2_t a0 = fast_decode_tile_rate12_step<false>(c0, c1, lane, 0u);
                const uint32_t sl0 = (pair * 2u) * 4u + lane_high * 2u;
                const uint32_t b00 = static_cast<uint32_t>(__shfl(static_cast<int>(qw), static_cast<int>(sl0)));
                const uint32_t b01 = static_cast<uint32_t>(__shfl(static_cast<int>(qw), static_cast<int>(sl0 + 1u)));
                acci = signed_dot4(a0[0], static_cast<int32_t>(b00), acci);
                acci = signed_dot4(a0[1], static_cast<int32_t>(b01), acci);

                const fast_i32x2_t a1 = fast_decode_tile_rate12_step<false>(c1, c2, lane, 16u);
                const uint32_t sl1 = (pair * 2u + 1u) * 4u + lane_high * 2u;
                const uint32_t b10 = static_cast<uint32_t>(__shfl(static_cast<int>(qw), static_cast<int>(sl1)));
                const uint32_t b11 = static_cast<uint32_t>(__shfl(static_cast<int>(qw), static_cast<int>(sl1 + 1u)));
                acci = signed_dot4(a1[0], static_cast<int32_t>(b10), acci);
                acci = signed_dot4(a1[1], static_cast<int32_t>(b11), acci);

                c0 = n0;
                c1 = n1;
                c2 = n2;
            }
            acci += __shfl_xor(acci, 16u);
            acc += static_cast<float>(acci) * s_qs[kc];
        }

        if (lane_high == 0u) {
            s_yprime[warp * 16u + lane16] = acc * grid_step;
        }
        lds_barrier();

        if (tid < 32u) {
            float v[4];
            rotate_out_128_vec(s_yprime, a.svh + nb * 128u, v, tid);
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t col = nb * 128u + tid * 4u + j;
                if (col < a.unpadded_vocab) {
                    const float capped = soft_cap(v[j], a.logit_softcap);
                    if constexpr (!kArgmaxOnly) {
                        a.logits_out[col] = capped;
                    }
                    if (track_top) {
                        if (!isfinite(v[j]) || !isfinite(capped)) {
                            saw_nonfinite = true;
                        } else {
                            const int32_t cid = static_cast<int32_t>(col);
                            if (capped > best_v || (capped == best_v && cid < best_id)) {
                                sec_v = best_v;
                                sec_id = best_id;
                                best_v = capped;
                                best_id = cid;
                            } else if (capped > sec_v || (capped == sec_v && cid < sec_id)) {
                                sec_v = capped;
                                sec_id = cid;
                            }
                        }
                    }
                    if (track_ent && isfinite(capped)) {
                        if (capped > ent_m) {
                            const float d = ent_m - capped;
                            const float sc = (isfinite(ent_m) && d > -25.0f) ? expf(d) : 0.0f;
                            ent_s = (sc > 0.0f) ? ((ent_s + ent_z * (capped - ent_m)) * sc) : 0.0f;
                            ent_z = (sc > 0.0f) ? (ent_z * sc + 1.0f) : 1.0f;
                            ent_m = capped;
                        } else {
                            const float d = capped - ent_m;
                            if (d > -25.0f) {
                                const float e = expf(d);
                                ent_z += e;
                                ent_s += e * (-d);
                            }
                        }
                    }
                }
            }
        }
        lds_barrier();
    }

    if (track_top) {
        const uint32_t out_k = kArgmaxOnly ? kInkling2McuLmTopKPerBlock : 2u;
        if (warp == 0u) {
            const bool any_bad = (__ballot(saw_nonfinite) != 0ull);
            float lv = best_v;
            int32_t li = best_id;
            float sv = sec_v;
            int32_t si = sec_id;
#pragma clang loop unroll(disable)
            for (uint32_t k = 0u; k < out_k; ++k) {
                float rv = lv;
                int32_t ri = li;
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                    const float ov = __shfl_xor(rv, off, 32);
                    const int32_t oi = __shfl_xor(ri, off, 32);
                    if (ov > rv || (ov == rv && oi < ri)) {
                        rv = ov;
                        ri = oi;
                    }
                }
                if (li == ri && lv == rv) {
                    lv = sv;
                    li = si;
                    sv = -INFINITY;
                    si = INT32_MAX;
                }
                if (lane == 0u) {
                    const uint32_t dst_idx = k * a.num_blocks + blockIdx.x;
                    if (any_bad && k == 0u) {
                        a.block_max_val[dst_idx] = NAN;
                        if constexpr (kArgmaxOnly) a.block_max_id[dst_idx] = -1;
                    } else if (any_bad || !isfinite(rv) || ri == INT32_MAX) {
                        a.block_max_val[dst_idx] = -INFINITY;
                        if constexpr (kArgmaxOnly) a.block_max_id[dst_idx] = INT32_MAX;
                    } else {
                        a.block_max_val[dst_idx] = rv;
                        if constexpr (kArgmaxOnly) a.block_max_id[dst_idx] = ri;
                    }
                }
            }
        }
    }

    if (track_ent) {
        if (warp == 0u) {
            float bm = ent_m;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                const float om = __shfl_xor(bm, off, 32);
                if (isfinite(om) && (!isfinite(bm) || om > bm)) bm = om;
            }
            const float d = ent_m - bm;
            const float sc = (isfinite(ent_m) && isfinite(bm) && d > -25.0f) ? expf(d) : 0.0f;
            float tz = (sc > 0.0f) ? (ent_z * sc) : 0.0f;
            float ts = (sc > 0.0f) ? ((ent_s + ent_z * (bm - ent_m)) * sc) : 0.0f;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                tz += __shfl_xor(tz, off, 32);
                ts += __shfl_xor(ts, off, 32);
            }
            if (lane == 0u) {
                a.block_z[blockIdx.x] = tz;
                a.block_s[blockIdx.x] = ts;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void shelf_gpu_mcu_inkling2_exl3_lm_head_logits(
    const Inkling2McuLmHeadArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    lm_head_exl3_rate12_body<false>(*a);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256) void shelf_gpu_mcu_inkling2_exl3_lm_head_argmax(
    const Inkling2McuLmHeadArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    lm_head_exl3_rate12_body<true>(*a);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__device__ __forceinline__ uint64_t splitmix64_next(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31u);
}

extern "C" __global__ __launch_bounds__(256, 1) void shelf_gpu_mcu_inkling2_exl3_loop_step(
    const Inkling2McuLoopStepArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    constexpr uint32_t kCandCap = kInkling2McuLmHeadBlocks * kInkling2McuLmTopKPerBlock;
    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];
    __shared__ float s_cval[kCandCap];
    __shared__ int32_t s_cid[kCandCap];
    __shared__ uint32_t s_ban[kInkling2McuMaxBranchBan];
    __shared__ uint32_t s_ban_n;
    __shared__ uint32_t s_boost_rem;
    __shared__ float s_eff_temp;

    uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nb = a->num_blocks;

    if (tid == 0u) {
        uint32_t bn = (a->branch_ban_count != nullptr) ? *a->branch_ban_count : 0u;
        if (bn > kInkling2McuMaxBranchBan) bn = kInkling2McuMaxBranchBan;
        s_ban_n = bn;
        for (uint32_t k = 0u; k < bn; ++k) {
            s_ban[k] = (a->branch_ban_tokens != nullptr) ? a->branch_ban_tokens[k] : UINT32_MAX;
        }
        const uint32_t brem = (a->branch_boost_rem != nullptr) ? *a->branch_boost_rem : 0u;
        s_boost_rem = brem;
        const float boost = ((bn > 0u || brem > 0u) && a->branch_temp_boost != nullptr) ? *a->branch_temp_boost : 0.0f;
        s_eff_temp = a->temperature + (boost > 0.0f ? boost : 0.0f);
    }
    lds_barrier();

    const uint32_t ban_n = s_ban_n;
    const uint32_t boost_rem = s_boost_rem;
    const float eff_temp = s_eff_temp;

    auto is_banned = [&](int32_t id) -> bool {
        if (ban_n == 0u || id < 0) return false;
        const uint32_t uid = static_cast<uint32_t>(id);
        for (uint32_t k = 0u; k < ban_n; ++k) {
            if (s_ban[k] == uid) return true;
        }
        return false;
    };

    if (eff_temp <= 0.0f) {
        const uint32_t scan_n = (ban_n > 0u)
            ? min(nb * kInkling2McuLmTopKPerBlock, kCandCap)
            : nb;
        float bv = -INFINITY;
        int32_t bi = INT32_MAX;
        bool bad = false;
        for (uint32_t i = tid; i < scan_n; i += 256u) {
            const float v = a->block_max_val[i];
            const int32_t id = a->block_max_id[i];
            if (i < nb && (isnan(v) || id < 0)) {
                bad = true;
            } else if (isfinite(v) && id >= 0 && static_cast<uint32_t>(id) < a->unpadded_vocab &&
                       !is_banned(id) &&
                       (v > bv || (v == bv && id < bi))) {
                bv = v;
                bi = id;
            }
        }
        const bool warp_bad = (__ballot(bad) != 0ull);
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_val[warp] = warp_bad ? NAN : bv;
            s_id[warp] = warp_bad ? -1 : bi;
        }
        lds_barrier();
        if (tid == 0u) {
            float best_v = -INFINITY;
            int32_t best_id = INT32_MAX;
            bool any_bad = false;
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (isnan(s_val[w]) || s_id[w] < 0) {
                    any_bad = true;
                } else if (s_val[w] > best_v || (s_val[w] == best_v && s_id[w] < best_id)) {
                    best_v = s_val[w];
                    best_id = s_id[w];
                }
            }
            const uint32_t step = *a->steps_done;
            if (any_bad || step >= kInkling2McuMaxBurst || !isfinite(best_v) || best_id < 0 ||
                static_cast<uint32_t>(best_id) >= a->unpadded_vocab) {
                *a->error_word = 1u;
                __threadfence_system();
                __scoped_atomic_store_n(a->loop_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            } else {
                const uint32_t tok = static_cast<uint32_t>(best_id);
                if (a->last_input_token != nullptr) *a->last_input_token = a->control_dev[0];
                if (a->last_pos != nullptr) *a->last_pos = a->control_dev[1];
                if (a->branch_ban_count != nullptr) *a->branch_ban_count = 0u;
                if (a->branch_boost_rem != nullptr && boost_rem > 1u) {
                    *a->branch_boost_rem = boost_rem - 1u;
                } else {
                    if (a->branch_boost_rem != nullptr) *a->branch_boost_rem = 0u;
                    if (a->branch_temp_boost != nullptr) *a->branch_temp_boost = 0.0f;
                }
                a->output_ring[step] = tok;
                const uint32_t next_step = step + 1u;
                *a->steps_done = next_step;
                const uint32_t next_pos = a->control_dev[1] + 1u;
                const bool hit_eos = (a->has_eos != 0u && tok == a->eos_token);
                const bool cont = (!hit_eos) && (next_step < a->max_steps) && (next_pos < a->pos_limit);
                if (cont) {
                    a->control_dev[0] = tok;
                    a->control_dev[1] = next_pos;
                }
                __threadfence_system();
                __scoped_atomic_store_n(
                    a->loop_continue_flag, cont ? 1u : 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        }
        ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
        return;
    }

    const uint32_t total_cands = min(nb * kInkling2McuLmTopKPerBlock, kCandCap);
    bool bad = false;
    for (uint32_t i = tid; i < kCandCap; i += 256u) {
        if (i < total_cands) {
            const float v = a->block_max_val[i];
            const int32_t id = a->block_max_id[i];
            if (i < nb && (isnan(v) || id < 0)) {
                bad = true;
            }
            if (isfinite(v) && id >= 0 && static_cast<uint32_t>(id) < a->unpadded_vocab && !is_banned(id)) {
                s_cval[i] = v;
                s_cid[i] = id;
            } else {
                s_cval[i] = -INFINITY;
                s_cid[i] = INT32_MAX;
            }
        } else {
            s_cval[i] = -INFINITY;
            s_cid[i] = INT32_MAX;
        }
    }
    const bool warp_bad = (__ballot(bad) != 0ull);
    if (lane == 0u) s_id[warp] = warp_bad ? 1 : 0;
    lds_barrier();

    for (uint32_t k = 2u; k <= kCandCap; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const uint32_t ix = ((tid & ~(j - 1u)) << 1u) + (tid & (j - 1u));
            const uint32_t iy = ix | j;
            const bool desc = ((ix & k) == 0u);
            const float vx = s_cval[ix];
            const int32_t idx = s_cid[ix];
            const float vy = s_cval[iy];
            const int32_t idy = s_cid[iy];
            const bool x_gt_y = (vx > vy) || (vx == vy && idx < idy);
            if (desc ? !x_gt_y : x_gt_y) {
                s_cval[ix] = vy;
                s_cid[ix] = idy;
                s_cval[iy] = vx;
                s_cid[iy] = idx;
            }
            lds_barrier();
        }
    }

    const float max_v = s_cval[0];
    const float inv_t = 1.0f / eff_temp;
    const uint32_t base_k = (a->top_k > 0u) ? a->top_k : ((a->temperature <= 0.0f && (ban_n > 0u || boost_rem > 0u)) ? 16u : total_cands);
    const uint32_t eff_k = (base_k < total_cands) ? base_k : total_cands;
    float local_z = 0.0f;
    for (uint32_t i = tid; i < kCandCap; i += 256u) {
        float w = 0.0f;
        if (i < eff_k && isfinite(s_cval[i]) && s_cid[i] != INT32_MAX) {
            const float d = (s_cval[i] - max_v) * inv_t;
            if (d > -18.0f) w = expf(d);
        }
        s_cval[i] = w;
        local_z += w;
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        local_z += __shfl_xor(local_z, off, 32);
    }
    if (lane == 0u) s_val[warp] = local_z;
    lds_barrier();

    if (tid == 0u) {
        bool any_bad = false;
        float tot_z = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (s_id[w] != 0) any_bad = true;
            tot_z += s_val[w];
        }
        const uint32_t step = *a->steps_done;
        if (any_bad || step >= kInkling2McuMaxBurst || !isfinite(max_v) ||
            s_cid[0] == INT32_MAX || !(tot_z > 0.0f)) {
            *a->error_word = 1u;
            __threadfence_system();
            __scoped_atomic_store_n(a->loop_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            const float tp = fminf(fmaxf(a->top_p, 1e-6f), 1.0f);
            const float target_z = tot_z * tp;
            uint32_t cut = 0u;
            float cum = 0.0f;
            for (uint32_t i = 0u; i < eff_k; ++i) {
                const float w = s_cval[i];
                if (!(w > 0.0f)) break;
                cum += w;
                cut = i + 1u;
                if (cum >= target_z) break;
            }
            if (cut == 0u) cut = 1u;
            uint64_t rng = (a->rng_state != nullptr) ? *a->rng_state : 0x123456789abcdef0ull;
            const uint64_t rv = splitmix64_next(rng);
            if (a->rng_state != nullptr) *a->rng_state = rng;
            const float u = static_cast<float>(rv >> 40u) * (1.0f / 16777216.0f);
            const float thresh = u * cum;
            float acc = 0.0f;
            int32_t chosen = s_cid[0];
            for (uint32_t i = 0u; i < cut; ++i) {
                acc += s_cval[i];
                if (thresh <= acc) {
                    chosen = s_cid[i];
                    break;
                }
            }
            const uint32_t tok = static_cast<uint32_t>(chosen);
            if (a->last_input_token != nullptr) *a->last_input_token = a->control_dev[0];
            if (a->last_pos != nullptr) *a->last_pos = a->control_dev[1];
            if (a->branch_ban_count != nullptr) *a->branch_ban_count = 0u;
            if (a->branch_boost_rem != nullptr && boost_rem > 1u) {
                *a->branch_boost_rem = boost_rem - 1u;
            } else {
                if (a->branch_boost_rem != nullptr) *a->branch_boost_rem = 0u;
                if (a->branch_temp_boost != nullptr) *a->branch_temp_boost = 0.0f;
            }
            a->output_ring[step] = tok;
            const uint32_t next_step = step + 1u;
            *a->steps_done = next_step;
            const uint32_t next_pos = a->control_dev[1] + 1u;
            const bool hit_eos = (a->has_eos != 0u && tok == a->eos_token);
            const bool cont = (!hit_eos) && (next_step < a->max_steps) && (next_pos < a->pos_limit);
            if (cont) {
                a->control_dev[0] = tok;
                a->control_dev[1] = next_pos;
            }
            __threadfence_system();
            __scoped_atomic_store_n(
                a->loop_continue_flag, cont ? 1u : 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256) void shelf_gpu_mcu_inkling2_exl3_conv_snapshot(
    const Inkling2McuConvSnapArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    if (a != nullptr && a->states != nullptr && a->snap_conv_buf != nullptr &&
        a->mode_ptr != nullptr && a->slot_ptr != nullptr && a->pos_ptr != nullptr) {
        const uint32_t mode = *a->mode_ptr;
        const uint32_t slot = *a->slot_ptr;
        const uint32_t pos = *a->pos_ptr;
        if (slot < a->max_snapshots) {
            constexpr uint32_t kKvU4 = kInkling2McuKvWidth / 8u;
            constexpr uint32_t kHidU4 = kInkling2McuHidden / 8u;
            constexpr uint32_t kRowU4 = kInkling2McuConvSnapRowElems / 8u;
            constexpr uint32_t kTotalTasks = kInkling2McuVisits * kInkling2McuConvSnapTaps;
            bf16_t* slot_base = a->snap_conv_buf + static_cast<size_t>(slot) * kInkling2McuConvSnapSlotElems;
            for (uint32_t task = blockIdx.x; task < kTotalTasks; task += gridDim.x) {
                const uint32_t visit = task / kInkling2McuConvSnapTaps;
                const uint32_t tap = task - visit * kInkling2McuConvSnapTaps;
                const int32_t src_pos = static_cast<int32_t>(pos) - 1 - static_cast<int32_t>(tap);
                if (src_pos < 0) continue;
                const uint32_t ring_row = static_cast<uint32_t>(src_pos) & (kInkling2McuHistoryRing - 1u);
                const Inkling2McuStateDesc& st = a->states[visit];
                uint4* snap_row = reinterpret_cast<uint4*>(
                    slot_base + static_cast<size_t>(task) * kInkling2McuConvSnapRowElems);
                uint4* k_ptr = reinterpret_cast<uint4*>(
                    st.k_conv + static_cast<size_t>(ring_row) * kInkling2McuKvWidth);
                uint4* v_ptr = reinterpret_cast<uint4*>(
                    st.v_conv + static_cast<size_t>(ring_row) * kInkling2McuKvWidth);
                uint4* a_ptr = reinterpret_cast<uint4*>(
                    st.attn_conv + static_cast<size_t>(ring_row) * kInkling2McuHidden);
                uint4* m_ptr = reinterpret_cast<uint4*>(
                    st.mlp_conv + static_cast<size_t>(ring_row) * kInkling2McuHidden);
                for (uint32_t i = threadIdx.x; i < kRowU4; i += 256u) {
                    uint4* state_elem = nullptr;
                    if (i < kKvU4) {
                        state_elem = k_ptr + i;
                    } else if (i < 2u * kKvU4) {
                        state_elem = v_ptr + (i - kKvU4);
                    } else if (i < 2u * kKvU4 + kHidU4) {
                        state_elem = a_ptr + (i - 2u * kKvU4);
                    } else {
                        state_elem = m_ptr + (i - 2u * kKvU4 - kHidU4);
                    }
                    if (mode == 0u) {
                        snap_row[i] = *state_elem;
                    } else {
                        *state_elem = snap_row[i];
                    }
                }
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

}

#endif
