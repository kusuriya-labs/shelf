#include <shelf/kernels/fused/qwen4_35b/megakernel.h>
#include <shelf/kernels/fused/detail/qsa_common.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/fused/exl3/group_body.h>
#include <shelf/runtime/program/device_program.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace shelf::kernel {
namespace {

using namespace exl3_detail;
using namespace exl3_detail::mul24;
namespace rot = detail::rotg4;

using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));
using short4_t = short __attribute__((ext_vector_type(4)));
using short8_t = short __attribute__((ext_vector_type(8)));

constexpr uint32_t kGrid = kQwen4_35bGrid;        // 128
constexpr uint32_t kThreads = kQwen4_35bThreads;  // 256
constexpr uint32_t kH = kQwen4_35bHidden;         // 2048
constexpr uint32_t kHc = kQwen4_35bHc;            // 4
constexpr uint32_t kW = kQwen4_35bWidth;          // 8192
constexpr uint32_t kE = kQwen4_35bExperts;        // 256
constexpr uint32_t kTopK = kQwen4_35bTopK;        // 8
constexpr uint32_t kI = kQwen4_35bMoeInter;       // 512

static_assert(kQwen4_35bScratchOffQCodes - kQwen4_35bScratchOffYprime >=
                  8u * kQwen4_35bHidden * sizeof(float),
              "yprime_split scratch capacity exceeded");
static_assert(kQwen4_35bScratchOffQScales - kQwen4_35bScratchOffQCodes >= 320u * 128u,
              "q_codes scratch capacity exceeded");
static_assert(kQwen4_35bScratchOffUnion - kQwen4_35bScratchOffQScales >= 1024u * sizeof(float),
              "q_scales scratch capacity exceeded");

constexpr uint32_t kRotG4PartialFloats = 258u;
constexpr uint8_t kEncBf16 = 0u;
constexpr uint8_t kEncInt8W32 = 6u;

__device__ __forceinline__ bool is_hc_fast_enc(uint8_t enc) noexcept {
    return enc == kEncBf16 || enc == kEncInt8W32;
}

enum GemmMode : uint8_t {
    kGemmNone = 0u,
    kGemmLinear = 1u,
    kGemmLinearPack = 2u,
    kGemmMoeSharedP1 = 3u,
    kGemmMoeP1 = 4u,
    kGemmMoeP2 = 5u,
};

struct alignas(16) Qwen4SharedMem {
    alignas(16) uint8_t args_buf[sizeof(Qwen4_35bMegakernelArgs)];
    alignas(16) uint8_t ld_buf[sizeof(Qwen4_35bLayerDesc)];
    uint64_t base_epoch;
    uint32_t cta_lds;
    uint32_t tile;
    uint32_t moe_waited;
    float red[256];
    union {
        struct {
            alignas(16) float accum[256];
            alignas(16) uint32_t shared_q_codes[128];
            float shared_q_scales[4];
        } exl3;
        struct {
            float4 kv[8][16];
            float4 sq[8][16];
            float kq[8];
            float d_t;
            float beta;
        } gdn;
        struct {
            float pooled_norm[128];
        } rope;
        struct {
            uint32_t hist[2048];
        } sel;
    } u;
};

static_assert(sizeof(Qwen4SharedMem) <= 32768u, "SharedMem must stay within 32 KiB for gfx1201");

__device__ __forceinline__ float bf16_ptr(const bf16_t* p) {
    return __uint_as_float(static_cast<uint32_t>(p->data) << 16u);
}

__device__ __forceinline__ float bf16_short(short s) {
    return __uint_as_float(static_cast<uint32_t>(static_cast<uint16_t>(s)) << 16u);
}

__device__ __forceinline__ bf16_t to_bf16(float x) {
    return bf16_t{f32_to_bf16_rne_device(x)};
}

__device__ __forceinline__ void grid_barrier(Qwen4_35bCtrl* ctrl, uint64_t& base_epoch,
                                             uint32_t tid) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0u) {
        const uint64_t target = ++base_epoch;
        const uint64_t old = __scoped_atomic_fetch_add(
            &ctrl->arrival, 1ull, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (old == target * kGrid - 1ull) {
            __scoped_atomic_store_n(&ctrl->flag, target, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(&ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) <
                   target) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

__device__ __forceinline__ void grid_barrier_reset_queues(
    Qwen4_35bCtrl* ctrl, uint64_t& base_epoch, uint32_t tid) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0u) {
        const uint64_t target = ++base_epoch;
        const uint64_t old = __scoped_atomic_fetch_add(
            &ctrl->arrival, 1ull, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (old == target * kGrid - 1ull) {
            __scoped_atomic_store_n(&ctrl->plan_ready, 0u, __ATOMIC_RELAXED,
                                    __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&ctrl->queue_p1, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&ctrl->queue_p2, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&ctrl->flag, target, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(&ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) <
                   target) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

__device__ __forceinline__ int32x2_t decode_exl3_tile_a(
    const uint32_t* tile, uint32_t rate_x2, uint32_t lane) {
    const uint32_t kWords = 4u * rate_x2;
    const uint32_t kBits = 128u * rate_x2;
    const uint32_t base_bit = (lane * 4u * rate_x2 + rate_x2 / 2u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;

    const uint32_t w0 = tile[i0];
    const uint32_t w1 = tile[i1];
    uint32_t packed0 = 0u;
    uint32_t packed1 = 0u;

    if (rate_x2 == 7u) {
        uint32_t half_ua = 0u, half_ub = 0u;
        prepare_half_windows<7u>(w0, w1, 0u, off, lane, half_ua, half_ub);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t state = trellis_state_half7(half_ua, half_ub, i);
            const uint32_t b = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
            if (i < 4u) packed0 |= b << (i * 8u);
            else packed1 |= b << ((i - 4u) * 8u);
        }
    } else if (rate_x2 == 6u) {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t state = trellis_state_3bit(w0, w1, off, i);
            const uint32_t b = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
            if (i < 4u) packed0 |= b << (i * 8u);
            else packed1 |= b << ((i - 4u) * 8u);
        }
    } else {
        const uint32_t max_rel_end = (7u * rate_x2 + (rate_x2 & 1u)) / 2u + 16u;
        const uint32_t w2 = (off + max_rel_end > 64u) ? tile[i2] : 0u;
        const uint64_t u01 = prepare_dynamic_u01(w0, w1, w2, off);
#pragma clang loop unroll(disable)
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t state = trellis_state_dynamic64(u01, w2, off, rate_x2, i);
            const uint32_t b = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
            if (i < 4u) packed0 |= b << (i * 8u);
            else packed1 |= b << ((i - 4u) * 8u);
        }
    }

    int32x2_t a;
    a[0] = static_cast<int32_t>(packed0 ^ 0x80808080u);
    a[1] = static_cast<int32_t>(packed1 ^ 0x80808080u);
    return a;
}

__device__ __forceinline__ uint32_t quantize_128_chunk(
    float v0, float v1, float v2, float v3, uint32_t lane, float& scale_out, bool exact_div) {
    exl3_detail::fwht128(v0, v1, v2, v3, lane);
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
    float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        peak = fmaxf(peak, __shfl_xor(peak, off, 32));
    const float scale = peak / 127.0f;
    scale_out = scale;
    const float inv = (!exact_div && scale > 0.0f) ? (1.0f / scale) : 0.0f;
    auto q = [&](float x) -> uint32_t {
        const float qv = scale > 0.0f
            ? fminf(fmaxf(rintf(exact_div ? __fdiv_rn(x, scale) : (x * inv)), -128.0f), 127.0f)
            : 0.0f;
        return static_cast<uint32_t>(static_cast<int32_t>(qv)) & 0xFFu;
    };
    return q(v0) | (q(v1) << 8u) | (q(v2) << 16u) | (q(v3) << 24u);
}

__device__ __forceinline__ void quantize_128_chunk_suh(
    const bf16_t* input,
    const bf16_t* up_or_null,
    const uint16_t* suh,
    uint32_t k_chunk,
    uint32_t lane,
    bool exact_div,
    uint32_t* q_codes_dst_u32,
    float* q_scale_dst) {
    const uint32_t off = k_chunk * 128u + lane * 4u;
    auto load_x = [&](uint32_t idx) -> float {
        const float g = bf16_ptr(input + idx);
        const float a = (up_or_null != nullptr)
            ? __bfloat162float(__float2bfloat16(bf16_ptr(up_or_null + idx) * (g / (1.0f + __expf(-g)))))
            : g;
        return a * f16_bits_to_f32(suh[idx]);
    };
    float scale = 0.0f;
    const uint32_t packed = quantize_128_chunk(
        load_x(off + 0u), load_x(off + 1u), load_x(off + 2u), load_x(off + 3u),
        lane, scale, exact_div);
    q_codes_dst_u32[lane] = packed;
    if (lane == 0u) *q_scale_dst = scale;
}

__device__ __forceinline__ void resolve_exl3_expert_block(
    const runtime::WeightSlot& w, uint32_t expert_idx, uint32_t n_block,
    const uint32_t*& trellis_out, uint32_t& rate_x2_out, uint32_t& local_nt_out) {
    if (w.exl3_ka == 0u && w.compute_codes != nullptr) {
        const auto* rblocks =
            static_cast<const ::shelf::quantization::exl3::RateBlock*>(w.compute_codes);
        if (w.experts > 1u) {
            const auto& rb = rblocks[expert_idx];
            trellis_out = reinterpret_cast<const uint32_t*>(w.codes) + rb.word_offset;
            rate_x2_out = rb.rate_x2;
            local_nt_out = n_block * 8u;
        } else {
            const auto& rb = rblocks[n_block];
            trellis_out = reinterpret_cast<const uint32_t*>(w.codes) + rb.word_offset;
            rate_x2_out = rb.rate_x2;
            local_nt_out = 0u;
        }
    } else {
        const uint32_t* base = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w.codes) +
            static_cast<uint64_t>(expert_idx) * w.codes_batch_stride_bytes);
        trellis_out = base;
        rate_x2_out = 2u * w.exl3_ka + static_cast<uint32_t>(w.exl3_half);
        local_nt_out = n_block * 8u;
    }
}

__device__ __forceinline__ int32x2_t decode_exl3_tile_a_rate8(uint32_t w1, uint32_t lane) {
    const uint32_t w0 = __shfl(w1, (lane + 31u) & 31u);
    uint32_t packed0 = 0u;
    uint32_t packed1 = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t pos = 20u + i * 4u;
        const uint32_t e = pos + 16u;
        const uint32_t wl = (e - 1u) >> 5u;
        const uint32_t r = 32u - (e - 32u * wl);
        const uint32_t lo = wl == 0u ? w0 : w1;
        const uint32_t hi = wl == 0u ? 0u : w0;
        const uint32_t state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
        const uint32_t b3 =
            __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
        if (i < 4u) packed0 |= b3 << (i * 8u);
        else packed1 |= b3 << ((i - 4u) * 8u);
    }
    int32x2_t a;
    a[0] = static_cast<int32_t>(packed0 ^ 0x80808080u);
    a[1] = static_cast<int32_t>(packed1 ^ 0x80808080u);
    return a;
}

__device__ __forceinline__ void gemm_exl3_prequant_f32(
    bool nmajor,
    const uint32_t* trellis_base,
    uint32_t rate_x2,
    uint32_t local_nt_base,
    const uint32_t* __restrict__ q_codes_u32,
    const float* __restrict__ q_scales,
    uint32_t n,
    uint32_t k,
    uint32_t kc0,
    uint32_t kc1,
    float* partial_out128,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t k_tiles_total = k >> 4u;
    const uint32_t n_tiles_total = n >> 4u;
    const uint32_t local_nt = local_nt_base + warp;
    const uint32_t kWords = 4u * rate_x2;
    const uint64_t kt_stride = nmajor
        ? static_cast<uint64_t>(kWords)
        : static_cast<uint64_t>(n_tiles_total) * kWords;
    const uint64_t base_tile = nmajor
        ? (static_cast<uint64_t>(local_nt) * k_tiles_total + static_cast<uint64_t>(kc0) * 8u)
        : (static_cast<uint64_t>(kc0) * 8u * n_tiles_total + local_nt);
    const uint32_t* wp = trellis_base + base_tile * kWords;

    f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (kc0 < kc1) {
        const bool fast4 = (rate_x2 == 8u);
        uint32_t cur[4]{};
        uint32_t nxt[4]{};
        const uint32_t* wp_fast = wp + lane;
        if (fast4) {
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                cur[s] = *wp_fast;
                wp_fast += kt_stride;
            }
        }

        for (uint32_t kc = kc0; kc < kc1; ++kc) {
            const uint32_t qw = q_codes_u32[kc * 32u + lane];
            const float row_scale = q_scales[kc];
            int32x8_t acci{0, 0, 0, 0, 0, 0, 0, 0};
            if (fast4) {
#pragma clang loop unroll(disable)
                for (uint32_t kh = 0u; kh < 2u; ++kh) {
                    if (kh == 0u || kc + 1u < kc1) {
#pragma unroll
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            nxt[s] = *wp_fast;
                            wp_fast += kt_stride;
                        }
                    }
#pragma unroll
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        const int32x2_t a = decode_exl3_tile_a_rate8(cur[ks], lane);
                        const uint32_t ksub = kh * 4u + ks;
                        const uint32_t bw0 = __shfl(qw, ksub * 4u + lane_high * 2u);
                        const uint32_t bw1 = __shfl(qw, ksub * 4u + lane_high * 2u + 1u);
                        int32x2_t b;
                        b[0] = (lane16 == 0u) ? static_cast<int32_t>(bw0) : 0;
                        b[1] = (lane16 == 0u) ? static_cast<int32_t>(bw1) : 0;
                        acci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acci, false);
                    }
                    if (kh == 0u || kc + 1u < kc1) {
#pragma unroll
                        for (uint32_t s = 0u; s < 4u; ++s) cur[s] = nxt[s];
                    }
                }
            } else {
#pragma clang loop unroll(disable)
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const int32x2_t a = decode_exl3_tile_a(wp, rate_x2, lane);
                    wp += kt_stride;
                    const uint32_t bw0 = __shfl(qw, ks * 4u + lane_high * 2u);
                    const uint32_t bw1 = __shfl(qw, ks * 4u + lane_high * 2u + 1u);
                    int32x2_t b;
                    b[0] = (lane16 == 0u) ? static_cast<int32_t>(bw0) : 0;
                    b[1] = (lane16 == 0u) ? static_cast<int32_t>(bw1) : 0;
                    acci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acci, false);
                }
            }
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j)
                acc[j] += static_cast<float>(acci[j]) * row_scale;
        }
    }

    if (lane16 == 0u) {
        const float grid_step = ::shelf::quantization::exl3::kExl3Int8GridStep;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j)
            partial_out128[warp * 16u + lane_high * 8u + j] = acc[j] * grid_step;
    }
    __syncthreads();
}

__device__ __forceinline__ void rotate_out_128_bf16(
    const float* yprime128, const uint16_t* svh128, bf16_t* out128, uint32_t tid) {
    if (tid < 32u) {
        const uint32_t lane = tid;
        float v0 = yprime128[lane * 4u + 0u];
        float v1 = yprime128[lane * 4u + 1u];
        float v2 = yprime128[lane * 4u + 2u];
        float v3 = yprime128[lane * 4u + 3u];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        v0 = (v0 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 0u]);
        v1 = (v1 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 1u]);
        v2 = (v2 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 2u]);
        v3 = (v3 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 3u]);
        out128[lane * 4u + 0u] = to_bf16(v0);
        out128[lane * 4u + 1u] = to_bf16(v1);
        out128[lane * 4u + 2u] = to_bf16(v2);
        out128[lane * 4u + 3u] = to_bf16(v3);
    }
    __syncthreads();
}

__device__ __forceinline__ float block_reduce_sum_256(float val, Qwen4SharedMem& s, uint32_t tid) {
    s.red[tid] = val;
    __syncthreads();
    if (tid < 128u) s.red[tid] += s.red[tid + 128u];
    __syncthreads();
    if (tid < 64u) s.red[tid] += s.red[tid + 64u];
    __syncthreads();
    if (tid < 32u) {
        float x = s.red[tid] + s.red[tid + 32u];
        x += __shfl_xor(x, 16u);
        x += __shfl_xor(x, 8u);
        x += __shfl_xor(x, 4u);
        x += __shfl_xor(x, 2u);
        x += __shfl_xor(x, 1u);
        if (tid == 0u) s.red[0] = x;
    }
    __syncthreads();
    const float sum = s.red[0];
    __syncthreads();
    return sum;
}

__device__ __forceinline__ void rmsnorm_groups_bf16_all_ctas(
    const bf16_t* input,
    const bf16_t* weight,
    bf16_t* output,
    uint32_t num_groups,
    uint32_t group_size,
    float eps,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4SharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    if (cta < num_groups) {
        const uint32_t g = cta;
        const bf16_t* xi = input + g * group_size;
        const bf16_t* wi = weight + g * group_size;
        bf16_t* oi = output + g * group_size;
        const uint32_t lane = tid & 31u;
        const uint32_t wave = tid >> 5u;
        if (group_size == kThreads * 8u) {
            const uint32_t b0 = tid * 4u;
            const uint32_t b1 = b0 + kThreads * 4u;
            const short4_t xv0_raw = *reinterpret_cast<const short4_t*>(xi + b0);
            const short4_t xv1_raw = *reinterpret_cast<const short4_t*>(xi + b1);
            const short4_t wv0_raw = *reinterpret_cast<const short4_t*>(wi + b0);
            const short4_t wv1_raw = *reinterpret_cast<const short4_t*>(wi + b1);
            float xv0[4], xv1[4];
            float sum0 = 0.0f;
            float sum1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                xv0[j] = bf16_short(xv0_raw[j]);
                xv1[j] = bf16_short(xv1_raw[j]);
            }
            sum0 += xv0[0] * xv0[0];
            sum1 += xv0[1] * xv0[1];
            sum0 += xv0[2] * xv0[2];
            sum1 += xv0[3] * xv0[3];
            sum0 += xv1[0] * xv1[0];
            sum1 += xv1[1] * xv1[1];
            sum0 += xv1[2] * xv1[2];
            sum1 += xv1[3] * xv1[3];
            float wave_sum = sum0 + sum1;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) wave_sum += __shfl_down(wave_sum, off, 32);
            if (lane == 0u) s.red[wave] = wave_sum;
            __syncthreads();
            if (wave == 0u) {
                float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                if (lane == 0u) s.red[0] = rsqrtf(bsum / static_cast<float>(group_size) + eps);
            }
            __syncthreads();
            const float inv = s.red[0];
            short4_t ov0, ov1;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                ov0[j] = static_cast<short>(to_bf16((xv0[j] * inv) * (1.0f + bf16_short(wv0_raw[j]))).data);
                ov1[j] = static_cast<short>(to_bf16((xv1[j] * inv) * (1.0f + bf16_short(wv1_raw[j]))).data);
            }
            *reinterpret_cast<short4_t*>(oi + b0) = ov0;
            *reinterpret_cast<short4_t*>(oi + b1) = ov1;
        } else {
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            for (uint32_t base = tid * 4u; base < group_size; base += kThreads * 4u) {
                const float x0 = (base + 0u < group_size) ? bf16_ptr(xi + base + 0u) : 0.0f;
                const float x1 = (base + 1u < group_size) ? bf16_ptr(xi + base + 1u) : 0.0f;
                const float x2 = (base + 2u < group_size) ? bf16_ptr(xi + base + 2u) : 0.0f;
                const float x3 = (base + 3u < group_size) ? bf16_ptr(xi + base + 3u) : 0.0f;
                sum0 += x0 * x0 + x2 * x2;
                sum1 += x1 * x1 + x3 * x3;
            }
            float wave_sum = sum0 + sum1;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) wave_sum += __shfl_down(wave_sum, off, 32);
            if (lane == 0u) s.red[wave] = wave_sum;
            __syncthreads();
            if (wave == 0u) {
                float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                if (lane == 0u) s.red[0] = rsqrtf(bsum / static_cast<float>(group_size) + eps);
            }
            __syncthreads();
            const float inv = s.red[0];
            for (uint32_t base = tid * 4u; base < group_size; base += kThreads * 4u) {
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t i = base + j;
                    if (i < group_size) {
                        const float x = bf16_ptr(xi + i);
                        const float w = 1.0f + bf16_ptr(wi + i);
                        oi[i] = to_bf16((x * inv) * w);
                    }
                }
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void hc_inject_partials(
    const runtime::WeightSlot& inject_w,
    const bf16_t* normed,
    float* q_scales,
    Qwen4SharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (cta >= 64u && cta < 128u) {
        const uint32_t u = cta - 64u;
        const uint32_t row = u >> 4u;
        const uint32_t kblk = u & 15u;
        const uint32_t c = kblk * 512u + tid * 2u;
        const bf16_t* wrow = static_cast<const bf16_t*>(inject_w.device_ptr) + static_cast<uint64_t>(row) * kW;
        float acc = bf16_ptr(wrow + c) * bf16_ptr(normed + c) +
                    bf16_ptr(wrow + c + 1u) * bf16_ptr(normed + c + 1u);
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) s.red[warp] = acc;
        __syncthreads();
        if (warp == 0u) {
            float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
            if (lane == 0u) {
                q_scales[512u + row * 16u + kblk] = bsum;
            }
        }
    }
}

__device__ __forceinline__ void hc_inject_finish_warp(
    const float* q_scales,
    bf16_t* inject_out,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (warp < kHc && lane < 16u) {
        float acc = q_scales[512u + warp * 16u + lane];
#pragma unroll
        for (uint32_t off = 8u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) {
            const float inj_bf = __bfloat162float(__float2bfloat16(acc)) *
                                 (1.0f / static_cast<float>(kHc));
            inject_out[warp] = to_bf16(2.0f / (1.0f + __expf(-inj_bf)));
        }
    }
}

__device__ __forceinline__ void hc_inject_finish_and_silu(
    bool with_inject,
    bool already_silu,
    const runtime::WeightSlot& hc_up_w,
    bf16_t* hc_low,
    bf16_t* inject_out,
    uint32_t* q_codes_u32,
    float* q_scales,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    uint32_t cta,
    uint32_t tid) {
    if (cta == 0u) {
        if (!already_silu) {
            const float v = bf16_ptr(hc_low + tid) * (1.0f / static_cast<float>(kHc));
            hc_low[tid] = to_bf16(v / (1.0f + __expf(-v)));
            __syncthreads();
        }
        if (!is_hc_fast_enc(hc_up_w.encoding)) {
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            if (warp < 2u) {
                const uint16_t* suh = static_cast<const uint16_t*>(hc_up_w.exl3_suh);
                quantize_128_chunk_suh(hc_low, nullptr, suh, warp, lane, true,
                                       q_codes_u32 + warp * 32u, q_scales + warp);
            }
        }
    }
    if (with_inject && cta == 1u) {
        hc_inject_finish_warp(q_scales, inject_out, tid);
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void hc_mix_reduce(
    bool finish_inject,
    const float* q_scales,
    bf16_t* inject_out,
    const bf16_t* hc_up,
    const bf16_t* normed,
    bf16_t* mixed_out,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    uint32_t cta,
    uint32_t tid) {
    if (cta < 8u) {
        const uint32_t i = cta * kThreads + tid;
        if (i < kH) {
            float acc = 0.0f;
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                const uint32_t off = h * kH + i;
                const float g = 1.0f / (1.0f + __expf(-bf16_ptr(hc_up + off)));
                acc += g * bf16_ptr(normed + off);
            }
            mixed_out[i] = to_bf16(acc / static_cast<float>(kHc));
        }
    } else if (finish_inject && cta == 8u) {
        hc_inject_finish_warp(q_scales, inject_out, tid);
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void run_ple_tail(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    bf16_t* hyper_cur,
    bf16_t* hyper_nxt,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4SharedMem& s,
    uint32_t cta,
    uint32_t tid,
    uint32_t slot) {
    uint8_t* sc = args.scratch;
    bf16_t* ple_key = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleKey);
    bf16_t* ple_val = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleVal);
    bf16_t* ple_kn = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleKeyNorm);
    bf16_t* ple_qn = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleQueryNorm);
    bf16_t* ple_dot = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleDotGate);
    bf16_t* ple_bcast = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleBcast);
    bf16_t* ple_cn = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleConvNorm);
    bf16_t* ple_sc = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleShortConv);

    const bf16_t* nk_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_key].device_ptr);
    const bf16_t* nq_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_query].device_ptr);
    rmsnorm_groups_bf16_all_ctas(ple_key, nk_w, ple_kn, kHc, kH, args.eps, ctrl, next_epoch, s, cta, tid);
    rmsnorm_groups_bf16_all_ctas(hyper_cur, nq_w, ple_qn, kHc, kH, args.eps, ctrl, next_epoch, s, cta, tid);

    if (cta < kHc) {
        const bf16_t* kp = ple_kn + cta * kH;
        const bf16_t* qp = ple_qn + cta * kH;
        float acc = 0.0f;
        for (uint32_t i = tid; i < kH; i += kThreads) acc += bf16_ptr(kp + i) * bf16_ptr(qp + i);
        const float dot = block_reduce_sum_256(acc, s, tid);
        if (tid == 0u) {
            const float dot_bf = __bfloat162float(__float2bfloat16(dot));
            const float scaled = __bfloat162float(__float2bfloat16(dot_bf * (1.0f / sqrtf(2048.0f))));
            const float mag = fabsf(scaled);
            const float root = sqrtf(mag > 1.0e-6f ? mag : 1.0e-6f);
            const float sign = scaled < 0.0f ? -1.0f : (scaled > 0.0f ? 1.0f : 0.0f);
            ple_dot[cta] = to_bf16(sign * root);
        }
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (cta < 8u) {
        const uint32_t i = cta * kThreads + tid;
        const float v = bf16_ptr(ple_val + i);
#pragma unroll
        for (uint32_t h = 0u; h < kHc; ++h) {
            const float sig = 1.0f / (1.0f + expf(-bf16_ptr(ple_dot + h)));
            ple_bcast[h * kH + i] = to_bf16(v * sig);
        }
    }
    grid_barrier(ctrl, next_epoch, tid);

    const bf16_t* nc_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_conv].device_ptr);
    rmsnorm_groups_bf16_all_ctas(ple_bcast, nc_w, ple_cn, kHc, kH, args.eps, ctrl, next_epoch, s, cta, tid);

    if (cta < 32u && slot < args.ple_conv_max_sequences && args.ple_conv_state_base != nullptr) {
        const uint32_t ch = cta * kThreads + tid;
        bf16_t* state = args.ple_conv_state_base +
            static_cast<uint64_t>(slot) * args.ple_conv_slot_stride +
            static_cast<uint64_t>(ld.ple_state_index) * args.ple_conv_layer_stride;
        float hist[kQwen4_35bPleConvHist];
#pragma unroll
        for (uint32_t i = 0u; i < kQwen4_35bPleConvHist; ++i)
            hist[i] = bf16_ptr(state + static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch);
        const bf16_t* cw = static_cast<const bf16_t*>(args.params[ld.p_ple_conv].device_ptr) +
                           static_cast<uint64_t>(ch) * 4u;
        const float x = bf16_ptr(ple_cn + ch);
        const float y = bf16_ptr(cw + 0u) * hist[0] + bf16_ptr(cw + 1u) * hist[3] +
                        bf16_ptr(cw + 2u) * hist[6] + bf16_ptr(cw + 3u) * x;
        ple_sc[ch] = to_bf16(y / (1.0f + expf(-y)));
#pragma unroll
        for (uint32_t i = 0u; i + 1u < kQwen4_35bPleConvHist; ++i)
            state[static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch] = to_bf16(hist[i + 1u]);
        state[static_cast<uint64_t>(kQwen4_35bPleConvHist - 1u) * args.ple_conv_history_stride + ch] =
            to_bf16(x);
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (cta < 32u) {
        const uint32_t ch = cta * kThreads + tid;
        const float out_val =
            __bfloat162float(__float2bfloat16(bf16_ptr(ple_bcast + ch) + bf16_ptr(ple_sc + ch)));
        hyper_nxt[ch] = to_bf16(bf16_ptr(hyper_cur + ch) + out_val);
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void run_gdn_core(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4SharedMem& s,
    uint32_t cta,
    uint32_t tid,
    uint32_t slot) {
    uint8_t* sc = args.scratch;
    bf16_t* qkv = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffGdnQkv);
    bf16_t* z = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffGdnZ);
    bf16_t* b_buf = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffGdnAB);
    bf16_t* a_buf = b_buf + kQwen4_35bGdnValHeads;
    bf16_t* act = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffGdnAct);
    float* nq = reinterpret_cast<float*>(sc + kQwen4_35bOffGdnNq);
    float* nk = reinterpret_cast<float*>(sc + kQwen4_35bOffGdnNk);
    float* rec = reinterpret_cast<float*>(sc + kQwen4_35bOffGdnRec);
    bf16_t* gated = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffGdnGated);

    if (cta < 32u && slot < args.gdn_state.max_sequences) {
        const uint32_t ch = cta * kThreads + tid;
        bf16_t* cstate = args.gdn_state.conv_base +
            static_cast<uint64_t>(slot) * args.gdn_state.conv_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.gdn_state.conv_layer_stride;
        const float s0 = bf16_ptr(cstate + ch);
        const float s1 = bf16_ptr(cstate + args.gdn_state.conv_history_stride + ch);
        const float s2 = bf16_ptr(cstate + 2ull * args.gdn_state.conv_history_stride + ch);
        const bf16_t x_b = qkv[ch];
        const float x = bf16_ptr(&x_b);
        const bf16_t* cw = static_cast<const bf16_t*>(args.params[ld.p_attn0].device_ptr) +
                           static_cast<uint64_t>(ch) * 4u;
        const float y = bf16_ptr(cw + 0u) * s0 + bf16_ptr(cw + 1u) * s1 +
                        bf16_ptr(cw + 2u) * s2 + bf16_ptr(cw + 3u) * x;
        const bf16_t act_bf = to_bf16(y / (1.0f + expf(-y)));
        cstate[ch] = to_bf16(s1);
        cstate[args.gdn_state.conv_history_stride + ch] = to_bf16(s2);
        cstate[2ull * args.gdn_state.conv_history_stride + ch] = x_b;
        if (cta >= 16u) {
            act[ch] = act_bf;
        } else {
            const bool is_k = (cta >= 8u);
            const uint32_t half = tid >> 7u;
            const uint32_t head = (cta & 7u) * 2u + half;
            const uint32_t d = tid & 127u;
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const float xf = bf16_ptr(&act_bf);
            float ss = xf * xf;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) ss += __shfl_xor(ss, off);
            if (lane == 0u) s.red[warp] = ss;
            __syncthreads();
            const uint32_t hbase = half * 4u;
            const float hss =
                s.red[hbase] + s.red[hbase + 1u] + s.red[hbase + 2u] + s.red[hbase + 3u];
            const float inv = rsqrtf(hss + 1e-6f);
            const float post = is_k ? 1.0f : kInvSqrt128;
            float* dst = (is_k ? nk : nq) + head * kQwen4_35bGdnHeadDim;
            dst[d] = (xf * inv) * post;
        }
    } else if (cta >= 32u && cta < 64u && args.weights[ld.w_attn1].encoding != kEncBf16) {
        const uint32_t nb = cta - 32u;
        const float* yprime_split = reinterpret_cast<const float*>(sc + kQwen4_35bScratchOffYprime);
        if (tid < 128u) {
            s.u.exl3.accum[tid] =
                yprime_split[nb * 128u + tid] + yprime_split[(32u + nb) * 128u + tid];
        }
        __syncthreads();
        const uint16_t* svh = static_cast<const uint16_t*>(args.weights[ld.w_attn1].exl3_svh);
        rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u, z + nb * 128u, tid);
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (cta < 128u && slot < args.gdn_state.max_sequences) {
        constexpr uint32_t kVTile = 32u;
        constexpr uint32_t kV4 = kVTile / 4u;
        constexpr uint32_t kWk = 128u;
        constexpr uint32_t kWarps = 8u;
        constexpr uint32_t kRowsPerWave = kWk / kWarps;
        constexpr uint32_t kKStride = 32u / kV4;
        constexpr uint32_t kReps = kRowsPerWave / kKStride;

        const uint32_t v_head = cta >> 2u;
        const uint32_t vg = cta & 3u;
        const uint32_t v0 = vg * kVTile;
        const uint32_t qk_head = v_head >> 1u;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t lane_v4 = lane & (kV4 - 1u);
        const uint32_t lane_k = lane / kV4;

        if (tid == 0u) {
            const float dt_b = bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn1].device_ptr) + v_head);
            const float neg_exp_a = -__expf(
                bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn2].device_ptr) + v_head));
            const float bv = bf16_ptr(b_buf + v_head);
            const float av = bf16_ptr(a_buf + v_head);
            s.u.gdn.beta = 1.0f / (1.0f + __expf(-bv));
            s.u.gdn.d_t = __expf(neg_exp_a * __logf(1.0f + __expf(av + dt_b)));
        }

        const float* __restrict__ k_row = nk + qk_head * kWk;
        const float* __restrict__ q_row = nq + qk_head * kWk;
        float kq_local = 0.0f;
        float kl = 0.0f, ql = 0.0f;
        {
            const uint32_t k_wave_base = warp * kRowsPerWave;
            if (lane < kRowsPerWave) {
                kl = k_row[k_wave_base + lane];
                ql = q_row[k_wave_base + lane];
                kq_local = kl * ql;
            }
#pragma unroll
            for (uint32_t off = 8u; off >= 1u; off >>= 1u)
                kq_local += __shfl_xor(kq_local, off);
        }

        float* const state_head = args.gdn_state.recurrent_base +
            static_cast<uint64_t>(slot) * args.gdn_state.recurrent_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.gdn_state.recurrent_layer_stride +
            static_cast<uint64_t>(v_head) * kWk * 128u + v0 + lane_v4 * 4u;

        float4 s_reg[kReps];
        float4 kv_acc{0.0f, 0.0f, 0.0f, 0.0f};
        float4 sq_acc{0.0f, 0.0f, 0.0f, 0.0f};
        {
            const uint32_t k_wave_base = warp * kRowsPerWave;
#pragma unroll
            for (uint32_t r = 0u; r < kReps; ++r) {
                const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                const float4 sv = *reinterpret_cast<const float4*>(state_head + static_cast<size_t>(kk) * 128u);
                s_reg[r] = sv;
                const float kr = __shfl(kl, r * kKStride + lane_k);
                const float qr = __shfl(ql, r * kKStride + lane_k);
                kv_acc.x = __fmaf_rn(sv.x, kr, kv_acc.x);
                kv_acc.y = __fmaf_rn(sv.y, kr, kv_acc.y);
                kv_acc.z = __fmaf_rn(sv.z, kr, kv_acc.z);
                kv_acc.w = __fmaf_rn(sv.w, kr, kv_acc.w);
                sq_acc.x = __fmaf_rn(sv.x, qr, sq_acc.x);
                sq_acc.y = __fmaf_rn(sv.y, qr, sq_acc.y);
                sq_acc.z = __fmaf_rn(sv.z, qr, sq_acc.z);
                sq_acc.w = __fmaf_rn(sv.w, qr, sq_acc.w);
            }
#pragma unroll
            for (uint32_t off = kV4; off < 32u; off <<= 1u) {
                kv_acc.x += __shfl_xor(kv_acc.x, off);
                kv_acc.y += __shfl_xor(kv_acc.y, off);
                kv_acc.z += __shfl_xor(kv_acc.z, off);
                kv_acc.w += __shfl_xor(kv_acc.w, off);
                sq_acc.x += __shfl_xor(sq_acc.x, off);
                sq_acc.y += __shfl_xor(sq_acc.y, off);
                sq_acc.z += __shfl_xor(sq_acc.z, off);
                sq_acc.w += __shfl_xor(sq_acc.w, off);
            }
            if (lane_k == 0u) {
                s.u.gdn.kv[warp][lane_v4] = kv_acc;
                s.u.gdn.sq[warp][lane_v4] = sq_acc;
            }
            if (lane == 0u) s.u.gdn.kq[warp] = kq_local;
        }
        __syncthreads();

        {
            float4 kv_sum = s.u.gdn.kv[0][lane_v4];
            float4 sq_sum = s.u.gdn.sq[0][lane_v4];
            float kq_dot = s.u.gdn.kq[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWarps; ++w) {
                kv_sum.x += s.u.gdn.kv[w][lane_v4].x;
                kv_sum.y += s.u.gdn.kv[w][lane_v4].y;
                kv_sum.z += s.u.gdn.kv[w][lane_v4].z;
                kv_sum.w += s.u.gdn.kv[w][lane_v4].w;
                sq_sum.x += s.u.gdn.sq[w][lane_v4].x;
                sq_sum.y += s.u.gdn.sq[w][lane_v4].y;
                sq_sum.z += s.u.gdn.sq[w][lane_v4].z;
                sq_sum.w += s.u.gdn.sq[w][lane_v4].w;
                kq_dot += s.u.gdn.kq[w];
            }
            const float d_t = s.u.gdn.d_t;
            const float beta = s.u.gdn.beta;
            const bf16_t* vp = act + 2u * kQwen4_35bGdnKeyFeat + v_head * 128u + v0 + lane_v4 * 4u;
            float4 delta;
            delta.x = (bf16_ptr(vp + 0u) - kv_sum.x * d_t) * beta;
            delta.y = (bf16_ptr(vp + 1u) - kv_sum.y * d_t) * beta;
            delta.z = (bf16_ptr(vp + 2u) - kv_sum.z * d_t) * beta;
            delta.w = (bf16_ptr(vp + 3u) - kv_sum.w * d_t) * beta;

            if (warp == 0u && lane_k == 0u) {
                float4 out4;
                out4.x = __fmaf_rn(sq_sum.x, d_t, delta.x * kq_dot);
                out4.y = __fmaf_rn(sq_sum.y, d_t, delta.y * kq_dot);
                out4.z = __fmaf_rn(sq_sum.z, d_t, delta.z * kq_dot);
                out4.w = __fmaf_rn(sq_sum.w, d_t, delta.w * kq_dot);
                *reinterpret_cast<float4*>(rec + v_head * 128u + v0 + lane_v4 * 4u) = out4;
            }
            const uint32_t k_wave_base = warp * kRowsPerWave;
#pragma unroll
            for (uint32_t r = 0u; r < kReps; ++r) {
                const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                const float kr = __shfl(kl, r * kKStride + lane_k);
                float4 s_new;
                s_new.x = __fmaf_rn(s_reg[r].x, d_t, kr * delta.x);
                s_new.y = __fmaf_rn(s_reg[r].y, d_t, kr * delta.y);
                s_new.z = __fmaf_rn(s_reg[r].z, d_t, kr * delta.z);
                s_new.w = __fmaf_rn(s_reg[r].w, d_t, kr * delta.w);
                *reinterpret_cast<float4*>(state_head + static_cast<size_t>(kk) * 128u) = s_new;
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (cta < 32u) {
        const uint32_t v_head = cta;
        const float* rv = rec + v_head * 128u;
        const bf16_t* zv = z + v_head * 128u;
        const bf16_t* nw = static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr);
        bf16_t* dst = gated + v_head * 128u;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        if (warp == 0u) {
            float x0 = rv[lane * 4u + 0u], x1 = rv[lane * 4u + 1u];
            float x2 = rv[lane * 4u + 2u], x3 = rv[lane * 4u + 3u];
            float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) ss += __shfl_xor(ss, off);
            const float inv = rsqrtf(ss / 128.0f + args.eps);
            auto apply = [&](uint32_t k, float x) -> bf16_t {
                const float x_norm = __bfloat162float(__float2bfloat16(x * inv));
                const float rn = x_norm * bf16_ptr(nw + k);
                const float gz = 1.0f / (1.0f + __expf(-bf16_ptr(zv + k)));
                return to_bf16(rn * gz);
            };
            const bf16_t b0 = apply(lane * 4u + 0u, x0);
            const bf16_t b1 = apply(lane * 4u + 1u, x1);
            const bf16_t b2 = apply(lane * 4u + 2u, x2);
            const bf16_t b3 = apply(lane * 4u + 3u, x3);
            dst[lane * 4u + 0u] = b0;
            dst[lane * 4u + 1u] = b1;
            dst[lane * 4u + 2u] = b2;
            dst[lane * 4u + 3u] = b3;
            const auto& w_out = args.weights[ld.w_attn4];
            if (w_out.encoding != kEncBf16) {
                const uint16_t* suh =
                    static_cast<const uint16_t*>(w_out.exl3_suh) + v_head * 128u + lane * 4u;
                float qsc = 0.0f;
                const uint32_t packed = quantize_128_chunk(
                    bf16_ptr(&b0) * f16_bits_to_f32(suh[0]),
                    bf16_ptr(&b1) * f16_bits_to_f32(suh[1]),
                    bf16_ptr(&b2) * f16_bits_to_f32(suh[2]),
                    bf16_ptr(&b3) * f16_bits_to_f32(suh[3]),
                    lane, qsc, true);
                uint32_t* q_codes = reinterpret_cast<uint32_t*>(sc + kQwen4_35bScratchOffQCodes);
                float* q_scales = reinterpret_cast<float*>(sc + kQwen4_35bScratchOffQScales);
                q_codes[v_head * 32u + lane] = packed;
                if (lane == 0u) q_scales[v_head] = qsc;
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void qsa_pick_bin_and_zero(
    uint32_t* hist,
    uint32_t num_bins,
    uint32_t bins_per_thread,
    uint32_t shift,
    uint32_t rem_in,
    Qwen4_35bCtrl* ctrl,
    Qwen4SharedMem& s,
    uint32_t tid) {
    uint32_t local_cnt = 0u;
    for (uint32_t k = 0u; k < bins_per_thread; ++k) {
        local_cnt += hist[(num_bins - 1u) - (tid * bins_per_thread + k)];
    }
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    uint32_t w_incl = local_cnt;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t v = __shfl_up(w_incl, off, 32);
        if (lane >= off) w_incl += v;
    }
    if (lane == 31u) s.red[warp] = w_incl;
    __syncthreads();
    if (warp == 0u) {
        uint32_t ws = (lane < 8u) ? s.red[lane] : 0u;
#pragma unroll
        for (uint32_t off = 1u; off < 8u; off <<= 1u) {
            const uint32_t v = __shfl_up(ws, off, 32);
            if (lane >= off) ws += v;
        }
        if (lane < 8u) s.red[8u + lane] = ws;
    }
    __syncthreads();
    const uint32_t warp_base = (warp > 0u) ? s.red[8u + warp - 1u] : 0u;
    const uint32_t incl = warp_base + w_incl;
    const uint32_t excl = incl - local_cnt;
    if (excl < rem_in && incl >= rem_in) {
        uint32_t r = rem_in - excl;
        for (uint32_t k = 0u; k < bins_per_thread; ++k) {
            const uint32_t bin = (num_bins - 1u) - (tid * bins_per_thread + k);
            const uint32_t c = hist[bin];
            if (c >= r) {
                if (shift == 20u) ctrl->qsa_select_threshold = bin << 20u;
                else ctrl->qsa_select_threshold |= bin << shift;
                ctrl->qsa_selected_count = r;
                break;
            }
            r -= c;
        }
    }
    __syncthreads();
    for (uint32_t k = 0u; k < bins_per_thread; ++k) {
        hist[tid * bins_per_thread + k] = 0u;
    }
}

template <KVCacheDType kKvDType>
__device__ __forceinline__ void run_qsa_core(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4SharedMem& s,
    uint32_t cta,
    uint32_t tid,
    uint32_t slot,
    uint32_t pos) {
    uint8_t* sc = args.scratch;
    bf16_t* qproj = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaQproj);
    bf16_t* k_raw = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaKRaw);
    bf16_t* v_raw = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaVRaw);
    bf16_t* idx_qk = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaIdxQk);
    bf16_t* idx_q = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaIdxQ);
    bf16_t* q_rot = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaQRot);
    bf16_t* k_rot = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaKRot);
    float* attn_out = reinterpret_cast<float*>(sc + kQwen4_35bOffQsaAttnOut);
    bf16_t* attn_gated = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaAttnGated);
    float* attn_partials = reinterpret_cast<float*>(sc + kQwen4_35bOffAttnPartials);

    if (tid == 0u) s.tile = 0u;
    __syncthreads();

    if (cta < 18u) {
        const bool is_k = (cta >= 16u);
        const uint32_t head = is_k ? (cta - 16u) : cta;
        const bf16_t* src = is_k ? (k_raw + head * 256u) : (qproj + head * 512u);
        const bf16_t* nw = static_cast<const bf16_t*>(
            args.params[is_k ? ld.p_attn1 : ld.p_attn0].device_ptr);
        bf16_t* dst = (is_k ? k_rot : q_rot) + head * 256u;
        const float x = bf16_ptr(src + tid);
        const float sum_sq = block_reduce_sum_256(x * x, s, tid);
        const float inv = rsqrtf(sum_sq / 256.0f + args.eps);
        const float normed = (x * inv) * (1.0f + bf16_ptr(nw + tid));
        s.red[tid] = normed;
        __syncthreads();
        float y = normed;
        if (tid < 64u) {
            const uint32_t pi = tid < 32u ? tid : (tid - 32u);
            const uint32_t partner = tid < 32u ? (tid + 32u) : (tid - 32u);
            const float c = ctrl->qsa_rope_cos[pi];
            const float sn = ctrl->qsa_rope_sin[pi];
            y = tid < 32u ? __fmaf_rn(normed, c, -__fmul_rn(s.red[partner], sn))
                          : __fmaf_rn(normed, c, __fmul_rn(s.red[partner], sn));
        }
        dst[tid] = to_bf16(y);
    }

    if (cta >= 18u && cta < 22u) {
        const uint32_t ih = cta - 18u;
        const bf16_t* src = idx_qk + ih * 128u;
        const bf16_t* nw = static_cast<const bf16_t*>(args.params[ld.p_attn2].device_ptr);
        const float x = tid < 128u ? bf16_ptr(src + tid) : 0.0f;
        const float sum_sq = block_reduce_sum_256(x * x, s, tid);
        const float inv = rsqrtf(sum_sq / 128.0f + args.eps);
        const float normed = tid < 128u
            ? __bfloat162float(__float2bfloat16((x * inv) * (1.0f + bf16_ptr(nw + tid))))
            : 0.0f;
        if (tid < 128u) s.red[tid] = normed;
        __syncthreads();
        if (tid < 128u) {
            float y = normed;
            if (tid < 64u) {
                const uint32_t j = tid & 31u;
                const float frequency = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                    ? static_cast<float>(args.rope_inv_freq[j])
                    : powf(args.rope_theta, -2.0f * static_cast<float>(j) / 64.0f);
                const float angle = static_cast<float>(pos) * frequency;
                const float c = cosf(angle);
                const float fsn = sinf(angle);
                y = tid < 32u ? (normed * c - s.red[tid + 32u] * fsn)
                              : (normed * c + s.red[tid - 32u] * fsn);
            }
            idx_q[ih * 128u + tid] = to_bf16(y);
        }
    } else if (cta == 22u && slot < args.qsa_state.max_sequences) {
        bf16_t* pooled = args.qsa_state.pooled_base +
            static_cast<uint64_t>(slot) * args.qsa_state.pooled_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.qsa_state.pooled_layer_stride;
        bf16_t* partial = args.qsa_state.partial_base +
            static_cast<uint64_t>(slot) * args.qsa_state.partial_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.qsa_state.partial_layer_stride;
        uint32_t* pool_cnt_p = args.qsa_state.pool_count_base +
            static_cast<uint64_t>(slot) * args.qsa_state.count_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.qsa_state.count_layer_stride;
        uint32_t* part_cnt_p = args.qsa_state.partial_count_base +
            static_cast<uint64_t>(slot) * args.qsa_state.count_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.qsa_state.count_layer_stride;
        uint32_t part_cnt = *part_cnt_p;
        uint32_t pool_cnt = *pool_cnt_p;
        const bf16_t* k_in = idx_qk + 512u;
        if (tid < 128u) partial[static_cast<uint64_t>(part_cnt) * 128u + tid] = k_in[tid];
        ++part_cnt;
        __syncthreads();
        if (part_cnt == args.qsa_compress_ratio) {
            float mean = 0.0f;
            if (tid < 128u) {
                for (uint32_t i = 0u; i < args.qsa_compress_ratio; ++i)
                    mean += bf16_ptr(partial + static_cast<uint64_t>(i) * 128u + tid);
                mean /= static_cast<float>(args.qsa_compress_ratio);
            }
            const float sq = block_reduce_sum_256(mean * mean, s, tid);
            const float inv = detail::qsa::qsa_pooled_key_inv_rms(
                sq, kQwen4_35bIdxHeadDim, kQsaKeyCacheEps);
            const bf16_t* kw = static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr);
            const float k_normed = tid < 128u
                ? detail::qsa::qsa_pooled_key_norm_elem(mean, inv, kw, tid)
                : 0.0f;
            if (tid < 128u) s.u.rope.pooled_norm[tid] = k_normed;
            __syncthreads();
            if (tid < 128u && pool_cnt < args.qsa_max_blocks) {
                const uint32_t start = pos >= args.qsa_compress_ratio - 1u
                    ? pos - (args.qsa_compress_ratio - 1u) : 0u;
                bf16_t* dst = pooled + static_cast<uint64_t>(pool_cnt) * 128u;
                if (tid < 64u) {
                    const uint32_t j = tid & 31u;
                    const float frequency = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                        ? static_cast<float>(args.rope_inv_freq[j])
                        : powf(args.rope_theta, -2.0f * static_cast<float>(j) / 64.0f);
                    const float angle = static_cast<float>(start) * frequency;
                    const float c = cosf(angle);
                    const float fsn = sinf(angle);
                    dst[tid] = tid < 32u
                        ? to_bf16(s.u.rope.pooled_norm[tid] * c - s.u.rope.pooled_norm[tid + 32u] * fsn)
                        : to_bf16(s.u.rope.pooled_norm[tid] * c + s.u.rope.pooled_norm[tid - 32u] * fsn);
                } else {
                    dst[tid] = to_bf16(k_normed);
                }
            }
            ++pool_cnt;
            part_cnt = 0u;
        }
        if (tid == 0u) {
            *part_cnt_p = part_cnt;
            *pool_cnt_p = pool_cnt;
        }
    } else if constexpr (kKvDType == KVCacheDType::BF16) {
        if (cta == 23u && slot < args.table.max_sequences) {
            const uint32_t page_tokens = args.kv_bf16.page_tokens;
            const uint32_t pg_idx = pos / page_tokens;
            const uint32_t phys = pg_idx < args.table.block_table_stride
                ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + pg_idx]
                : args.kv_bf16.num_pages;
            if (phys < args.kv_bf16.num_pages) {
                const size_t tok_off = static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                    static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                    static_cast<size_t>(pos % page_tokens) * args.kv_bf16.elems_per_token;
                args.kv_bf16.v_pool[tok_off + tid] = v_raw[tid];
                args.kv_bf16.v_pool[tok_off + 256u + tid] = v_raw[256u + tid];
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (cta < 2u && slot < args.table.max_sequences) {
        const uint32_t kv_head = cta;
        if constexpr (kKvDType == KVCacheDType::BF16) {
            const uint32_t page_tokens = args.kv_bf16.page_tokens;
            const uint32_t pg_idx = pos / page_tokens;
            const uint32_t phys = pg_idx < args.table.block_table_stride
                ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + pg_idx]
                : args.kv_bf16.num_pages;
            if (phys < args.kv_bf16.num_pages) {
                const size_t tok_off =
                    static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                    static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                    static_cast<size_t>(pos % page_tokens) * args.kv_bf16.elems_per_token +
                    kv_head * 256u;
                args.kv_bf16.k_pool[tok_off + tid] = k_rot[kv_head * 256u + tid];
            }
        } else {
            const uint32_t page_tokens = args.rotg4_page_tokens;
            const uint32_t logical = pos / page_tokens;
            const uint32_t tok_in_pg = pos % page_tokens;
            const uint32_t phys = (logical < args.table.block_table_stride)
                ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + logical]
                : args.rotg4_num_pages;
            if (phys < args.rotg4_num_pages) {
                const uint32_t warp = tid >> 5u;
                const uint32_t lane = tid & 31u;
                uint32_t sid = 0xFFFFFFFFu;
                if (args.rotg4_format.sink_tokens > 0u && pos < args.rotg4_format.sink_tokens &&
                    args.rotg4_page_sink_ids != nullptr && args.rotg4_sink_slots > 0u &&
                    tok_in_pg < args.rotg4_sink_slot_tokens) {
                    sid = args.rotg4_page_sink_ids[phys];
                }
                if (warp < 2u) {
                    const bool is_k = (warp == 0u);
                    float x[8];
                    const bf16_t* src = (is_k ? k_rot : v_raw) + kv_head * 256u + lane * 8u;
                    const uint32_t salt = is_k ? rot::kSaltKQ : rot::kSaltVO;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        x[j] = fminf(65504.0f, fmaxf(-65504.0f, bf16_ptr(src + j))) *
                            rot::sign_of((lane + s.tile) * 8u + j, salt);
                    rot::wht32_warp(x, lane);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        x[j] = fminf(65504.0f, fmaxf(-65504.0f, x[j]));
                    if (sid < args.rotg4_sink_slots && args.k_rotg4_sink_pool_mut != nullptr &&
                        args.v_rotg4_sink_pool_mut != nullptr) {
                        const uint64_t soff =
                            (static_cast<uint64_t>(ld.state_index) * args.rotg4_sink_slots + sid) *
                                args.rotg4_sink_slot_tokens * args.rotg4_kv_heads * 256u +
                            (static_cast<uint64_t>(tok_in_pg) * args.rotg4_kv_heads + kv_head) * 256u +
                            lane * 8u;
                        uint16_t* dst = (is_k ? args.k_rotg4_sink_pool_mut : args.v_rotg4_sink_pool_mut) + soff;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j)
                            dst[j] = __half_as_ushort(__float2half(x[j]));
                    } else {
                        const uint64_t global_vec =
                            (static_cast<uint64_t>(ld.state_index) * args.rotg4_num_pages + phys) *
                                page_tokens * args.rotg4_kv_heads +
                            static_cast<uint64_t>(tok_in_pg) * args.rotg4_kv_heads + kv_head;
                        const uint32_t k_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
                        uint8_t* slot_ptr = is_k
                            ? (args.k_rotg4_pool_mut + global_vec * k_bytes)
                            : (args.v_rotg4_pool_mut + global_vec * 136u);
                        const uint32_t bits = is_k ? args.rotg4_format.k_bits : 4u;
                        const uint32_t g = lane >> 2u;
                        float sq = 0.0f, amax = 0.0f;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            sq += x[j] * x[j];
                            amax = fmaxf(amax, fabsf(x[j]));
                        }
                        const float rms_g = sqrtf(rot::sub4_sum(sq) * (1.0f / 32.0f) + 1e-12f);
                        const float amax_g = rot::sub4_max(amax);
                        constexpr float kGaussCands[4] = {0.84f, 0.96f, 1.09f, 1.22f};
                        uint32_t p4 = 0u, m8 = 0u;
                        uint32_t final_rg = 0u, final_mode = 0u;
                        uint16_t final_h16 = 0u;
                        if (bits == 5u) {
                            float best_s = 0.0f, best_score = -1.0f;
                            if (amax_g > 0.0f) {
                                for (int ci = 0; ci < 4; ++ci) {
                                    const float s0 = kGaussCands[ci] * rms_g;
                                    const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                                    float xc = 0.0f, cc = 0.0f;
#pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) {
                                        const uint32_t code = rot::nearest_g5(x[j] * inv_s);
                                        const float qv = rot::kG5F32[code];
                                        xc += x[j] * qv;
                                        cc += qv * qv;
                                    }
                                    xc = rot::sub4_sum(xc);
                                    cc = rot::sub4_sum(cc);
                                    const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                                    const float sc_val = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                                    if (sc_val > best_score) { best_score = sc_val; best_s = s1; }
                                }
                            }
                            const float sv = rot::groups_max(best_s);
                            const __half hv = __float2half(fminf(sv, 65504.0f));
                            const float svq = __half2float(hv);
                            if (svq > 0.0f) {
                                const int r = static_cast<int>(lrintf(63.0f * (best_s / svq)));
                                final_rg = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                            }
                            const float inv_sq = 1.0f / fmaxf(svq * (static_cast<float>(final_rg) * rot::kInv63), 1e-12f);
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t c = rot::nearest_g5(x[j] * inv_sq);
                                p4 |= (c & 0xFu) << (j * 4u);
                                m8 |= ((c >> 4u) & 1u) << j;
                            }
                            final_h16 = static_cast<uint16_t>(__half_as_ushort(hv) & 0x7FFFu);
                        } else {
                            float best_s0 = 0.0f, best_score0 = -1.0f;
                            if (amax_g > 0.0f) {
                                for (int ci = 0; ci < 4; ++ci) {
                                    const float s0 = kGaussCands[ci] * rms_g;
                                    const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                                    float xc = 0.0f, cc = 0.0f;
#pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) {
                                        const uint32_t code = rot::nearest_g4(x[j] * inv_s);
                                        const float qv = rot::kG4F32[code];
                                        xc += x[j] * qv;
                                        cc += qv * qv;
                                    }
                                    xc = rot::sub4_sum(xc);
                                    cc = rot::sub4_sum(cc);
                                    const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                                    const float sc_val = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                                    if (sc_val > best_score0) { best_score0 = sc_val; best_s0 = s1; }
                                }
                            }
                            const float sv0 = rot::groups_max(best_s0);
                            const __half hv0 = __float2half(fminf(sv0, 65504.0f));
                            const float sv0q = __half2float(hv0);
                            uint32_t rg0 = 0u;
                            if (sv0q > 0.0f) {
                                const int r = static_cast<int>(lrintf(63.0f * (best_s0 / sv0q)));
                                rg0 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                            }
                            const float sq0 = sv0q * (static_cast<float>(rg0) * rot::kInv63);
                            const float inv0 = 1.0f / fmaxf(sq0, 1e-12f);
                            float err0 = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t c = rot::nearest_g4(x[j] * inv0);
                                const float d = x[j] - rot::kG4F32[c] * sq0;
                                err0 += d * d;
                            }
                            err0 = rot::groups_sum(rot::sub4_sum(err0));

                            const float s1 = amax_g / rot::kMidRiseMaxF32;
                            const float sv1 = rot::groups_max(s1);
                            const __half hv1 = __float2half(fminf(sv1, 65504.0f));
                            const float sv1q = __half2float(hv1);
                            uint32_t rg1 = 0u;
                            if (sv1q > 0.0f) {
                                const int r = static_cast<int>(lrintf(63.0f * (s1 / sv1q)));
                                rg1 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                            }
                            const float step1 = (sv1q * (static_cast<float>(rg1) * rot::kInv63)) * rot::kInv55;
                            const float inv1 = 1.0f / fmaxf(step1, 1e-12f);
                            float err1 = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t c = rot::nearest_m4(x[j] * inv1);
                                const float d = x[j] - (2.0f * static_cast<float>(c) - 15.0f) * step1;
                                err1 += d * d;
                            }
                            err1 = rot::groups_sum(rot::sub4_sum(err1));
                            const bool use_mr = (err1 < err0);
                            final_mode = use_mr ? 1u : 0u;
                            final_rg = use_mr ? rg1 : rg0;
                            final_h16 = static_cast<uint16_t>(__half_as_ushort(use_mr ? hv1 : hv0) & 0x7FFFu);
                            const float fscale = use_mr ? step1 : sq0;
                            const float invf = 1.0f / fmaxf(fscale, 1e-12f);
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t c = use_mr ? rot::nearest_m4(x[j] * invf)
                                                          : rot::nearest_g4(x[j] * invf);
                                p4 |= (c & 0xFu) << (j * 4u);
                            }
                        }
                        reinterpret_cast<uint32_t*>(slot_ptr)[lane] = p4;
                        if (bits == 5u) {
                            const uint32_t sub = lane & 3u;
                            uint32_t mw = m8 << (sub * 8u);
                            mw |= __shfl_xor(mw, 1, 32);
                            mw |= __shfl_xor(mw, 2, 32);
                            if (sub == 0u) reinterpret_cast<uint32_t*>(slot_ptr + 128u)[g] = mw;
                        }
                        const uint64_t rc = ((lane & 3u) == 0u)
                            ? (static_cast<uint64_t>(final_rg & 0x3Full) << (g * 6u)) : 0ull;
                        uint32_t rlo = static_cast<uint32_t>(rc), rhi = static_cast<uint32_t>(rc >> 32u);
                        rlo |= __shfl_xor(rlo, 4, 32); rlo |= __shfl_xor(rlo, 8, 32); rlo |= __shfl_xor(rlo, 16, 32);
                        rhi |= __shfl_xor(rhi, 4, 32); rhi |= __shfl_xor(rhi, 8, 32); rhi |= __shfl_xor(rhi, 16, 32);
                        if (lane == 0u) {
                            const uint64_t hdr = static_cast<uint64_t>(final_h16) |
                                (static_cast<uint64_t>(final_mode & 1u) << 15u) |
                                ((static_cast<uint64_t>(rlo) | (static_cast<uint64_t>(rhi) << 32u)) << 16u);
                            rot::store_rotg4_hdr(slot_ptr, bits == 5u ? 168u : 136u, hdr);
                        }
                    }
                }
            }
        }
    }

    const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
    const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
    const uint32_t mask_words = (args.qsa_max_blocks + 31u) / 32u;
    uint32_t* mask_u32 = reinterpret_cast<uint32_t*>(args.block_mask);
    if (cta == 0u && tid == 0u) {
        ctrl->qsa_select_threshold = 0u;
        ctrl->qsa_selected_count = args.qsa_top_k;
    } else if (cta == 2u) {
        for (uint32_t i = tid; i < mask_words; i += kThreads) mask_u32[i] = 0u;
    }
    if (visible_blocks > args.qsa_top_k && slot < args.qsa_state.max_sequences && cta >= 3u) {
        for (uint32_t i = tid; i < 2048u; i += kThreads) s.u.sel.hist[i] = 0u;
        __syncthreads();
        const bf16_t* pooled = args.qsa_state.pooled_base +
            static_cast<uint64_t>(slot) * args.qsa_state.pooled_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.qsa_state.pooled_layer_stride;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t scorer_ctas = kGrid - 3u;
        const uint32_t gw = (cta - 3u) * 8u + warp;
        for (uint32_t b = gw; b < visible_blocks; b += scorer_ctas * 8u) {
            const bf16_t* kp = pooled + static_cast<uint64_t>(b) * 128u + lane * 4u;
            const float k0 = bf16_ptr(kp + 0u), k1 = bf16_ptr(kp + 1u);
            const float k2 = bf16_ptr(kp + 2u), k3 = bf16_ptr(kp + 3u);
            float total = 0.0f;
#pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                const bf16_t* qp = idx_q + h * 128u + lane * 4u;
                float dot = bf16_ptr(qp + 0u) * k0 + bf16_ptr(qp + 1u) * k1 +
                            bf16_ptr(qp + 2u) * k2 + bf16_ptr(qp + 3u) * k3;
                dot += __shfl_xor(dot, 16u); dot += __shfl_xor(dot, 8u);
                dot += __shfl_xor(dot, 4u); dot += __shfl_xor(dot, 2u); dot += __shfl_xor(dot, 1u);
                total += fmaxf(dot, 0.0f);
            }
            if (lane == 0u) {
                const float sc_val = total * args.qsa_scale;
                args.qsa_scores[b] = sc_val;
                const uint32_t bits = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
                atomicAdd(&s.u.sel.hist[(bits >> 20u) & 0x7FFu], 1u);
            }
        }
        __syncthreads();
        for (uint32_t i = tid; i < 2048u; i += kThreads) {
            const uint32_t v = s.u.sel.hist[i];
            if (v != 0u) atomicAdd(&ctrl->qsa_hist_a[i], v);
        }
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (visible_blocks <= args.qsa_top_k) {
        if (cta == 0u) {
            for (uint32_t b = tid; b < visible_blocks; b += kThreads) {
                atomicOr(&mask_u32[b >> 5u], 1u << (b & 31u));
                ctrl->qsa_sel_blocks[b] = b;
            }
            if (tid == 0u) {
                uint32_t sel_cnt = visible_blocks;
                if (complete < args.qsa_max_blocks && sel_cnt < kQwen4_35bIdxTopK + 1u) {
                    atomicOr(&mask_u32[complete >> 5u], 1u << (complete & 31u));
                    ctrl->qsa_sel_blocks[sel_cnt++] = complete;
                }
                ctrl->qsa_selected_count = sel_cnt;
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
    } else {
        if (cta == 0u) {
            qsa_pick_bin_and_zero(ctrl->qsa_hist_a, 2048u, 8u, 20u, args.qsa_top_k, ctrl, s, tid);
        }
        grid_barrier(ctrl, next_epoch, tid);

        {
            for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
            __syncthreads();
            const uint32_t prefix_val = ctrl->qsa_select_threshold;
            for (uint32_t b = cta * kThreads + tid; b < visible_blocks; b += kGrid * kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if ((bits & 0xFFF00000u) == prefix_val) {
                    atomicAdd(&s.u.sel.hist[(bits >> 10u) & 0x3FFu], 1u);
                }
            }
            __syncthreads();
            for (uint32_t i = tid; i < 1024u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_b[i], v);
            }
            grid_barrier(ctrl, next_epoch, tid);
            if (cta == 0u) {
                qsa_pick_bin_and_zero(ctrl->qsa_hist_b, 1024u, 4u, 10u,
                                      ctrl->qsa_selected_count, ctrl, s, tid);
            }
            grid_barrier(ctrl, next_epoch, tid);
        }

        {
            for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
            __syncthreads();
            const uint32_t prefix_val = ctrl->qsa_select_threshold;
            for (uint32_t b = cta * kThreads + tid; b < visible_blocks; b += kGrid * kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if ((bits & 0xFFFFFC00u) == prefix_val) {
                    atomicAdd(&s.u.sel.hist[bits & 0x3FFu], 1u);
                }
            }
            __syncthreads();
            for (uint32_t i = tid; i < 1024u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_a[i], v);
            }
            grid_barrier(ctrl, next_epoch, tid);
            if (cta == 0u) {
                qsa_pick_bin_and_zero(ctrl->qsa_hist_a, 1024u, 4u, 0u,
                                      ctrl->qsa_selected_count, ctrl, s, tid);
            }
            grid_barrier(ctrl, next_epoch, tid);
        }

        const uint32_t thresh = ctrl->qsa_select_threshold;
        const uint32_t b0 = static_cast<uint32_t>((static_cast<uint64_t>(cta) * visible_blocks) / kGrid);
        const uint32_t b1 = static_cast<uint32_t>((static_cast<uint64_t>(cta + 1u) * visible_blocks) / kGrid);
        {
            uint32_t l_gt = 0u, l_eq = 0u;
            for (uint32_t b = b0 + tid; b < b1; b += kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if (bits > thresh) ++l_gt;
                else if (bits == thresh) ++l_eq;
            }
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                l_gt += __shfl_down(l_gt, off, 32);
                l_eq += __shfl_down(l_eq, off, 32);
            }
            if (lane == 0u) {
                s.red[warp] = __uint_as_float(l_gt);
                s.red[8u + warp] = __uint_as_float(l_eq);
            }
            __syncthreads();
            if (warp == 0u) {
                uint32_t wg = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
                uint32_t we = (lane < 8u) ? __float_as_uint(s.red[8u + lane]) : 0u;
#pragma unroll
                for (uint32_t off = 4u; off > 0u; off >>= 1u) {
                    wg += __shfl_down(wg, off, 32);
                    we += __shfl_down(we, off, 32);
                }
                if (lane == 0u) {
                    ctrl->qsa_cta_gt[cta] = wg;
                    ctrl->qsa_cta_eq[cta] = we;
                }
            }
        }
        grid_barrier(ctrl, next_epoch, tid);

        {
            static_assert(kGrid <= 256u, "qsa cta prefix sum expects kGrid <= 256");
            constexpr uint32_t kGridWarps = (kGrid + 31u) / 32u;
            const uint32_t lane = tid & 31u;
            const uint32_t warp = tid >> 5u;
            const uint32_t cg = (tid < kGrid) ? ctrl->qsa_cta_gt[tid] : 0u;
            const uint32_t ce = (tid < kGrid) ? ctrl->qsa_cta_eq[tid] : 0u;
            uint32_t wg = cg, we = ce;
            if (tid < kGrid) {
#pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                    const uint32_t vg = __shfl_up(wg, off, 32);
                    const uint32_t ve = __shfl_up(we, off, 32);
                    if (lane >= off) { wg += vg; we += ve; }
                }
                if (lane == 31u || tid + 1u == kGrid) {
                    s.red[warp] = __uint_as_float(wg);
                    s.red[8u + warp] = __uint_as_float(we);
                }
            }
            __syncthreads();
            if (warp == 0u && lane < kGridWarps) {
                uint32_t wsg = __float_as_uint(s.red[lane]);
                uint32_t wse = __float_as_uint(s.red[8u + lane]);
#pragma unroll
                for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                    const uint32_t vg = __shfl_up(wsg, off, 32);
                    const uint32_t ve = __shfl_up(wse, off, 32);
                    if (lane >= off) { wsg += vg; wse += ve; }
                }
                s.red[16u + lane] = __uint_as_float(wsg);
                s.red[24u + lane] = __uint_as_float(wse);
            }
            __syncthreads();
            if (tid < kGrid) {
                const uint32_t excl_g =
                    ((warp > 0u) ? __float_as_uint(s.red[16u + warp - 1u]) : 0u) + wg - cg;
                const uint32_t excl_e =
                    ((warp > 0u) ? __float_as_uint(s.red[24u + warp - 1u]) : 0u) + we - ce;
                const uint32_t total_gt = __float_as_uint(s.red[16u + kGridWarps - 1u]);
                const uint32_t need =
                    (total_gt < args.qsa_top_k) ? (args.qsa_top_k - total_gt) : 0u;
                if (tid == cta) {
                    const uint32_t eq_avail = (need > excl_e) ? (need - excl_e) : 0u;
                    const uint32_t take_eq = (ce < eq_avail) ? ce : eq_avail;
                    const uint32_t eq_taken_before = (excl_e < need) ? excl_e : need;
                    s.red[32u] = __uint_as_float(excl_g + eq_taken_before);
                    s.red[33u] = __uint_as_float(take_eq);
                }
                if (cta == 0u && tid == 0u) {
                    uint32_t sel_cnt = total_gt + need;
                    if (sel_cnt > visible_blocks) sel_cnt = visible_blocks;
                    if (sel_cnt > kQwen4_35bIdxTopK) sel_cnt = kQwen4_35bIdxTopK;
                    if (complete < args.qsa_max_blocks && sel_cnt < kQwen4_35bIdxTopK + 1u) {
                        atomicOr(&mask_u32[complete >> 5u], 1u << (complete & 31u));
                        ctrl->qsa_sel_blocks[sel_cnt++] = complete;
                    }
                    ctrl->qsa_selected_count =
                        (sel_cnt < (kQwen4_35bIdxTopK + 1u)) ? sel_cnt : (kQwen4_35bIdxTopK + 1u);
                }
            }
            __syncthreads();
            uint32_t out_base = __float_as_uint(s.red[32u]);
            uint32_t eq_rem = __float_as_uint(s.red[33u]);
            for (uint32_t chunk = b0; chunk < b1; chunk += kThreads) {
                const uint32_t b = chunk + tid;
                uint32_t is_gt = 0u, is_eq = 0u;
                if (b < b1) {
                    const float sv = args.qsa_scores[b];
                    const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                    is_gt = (bits > thresh) ? 1u : 0u;
                    is_eq = (bits == thresh) ? 1u : 0u;
                }
                uint32_t p = (is_gt << 16u) | is_eq;
#pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                    const uint32_t v = __shfl_up(p, off, 32);
                    if (lane >= off) p += v;
                }
                if (lane == 31u) s.red[warp] = __uint_as_float(p);
                __syncthreads();
                if (warp == 0u) {
                    uint32_t ws = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
#pragma unroll
                    for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                        const uint32_t v = __shfl_up(ws, off, 32);
                        if (lane >= off) ws += v;
                    }
                    if (lane < 8u) s.red[8u + lane] = __uint_as_float(ws);
                }
                __syncthreads();
                const uint32_t wbase =
                    (warp > 0u) ? __float_as_uint(s.red[8u + warp - 1u]) : 0u;
                const uint32_t incl = wbase + p;
                const uint32_t excl = incl - ((is_gt << 16u) | is_eq);
                const uint32_t gt_excl = excl >> 16u;
                const uint32_t eq_excl = excl & 0xFFFFu;
                const uint32_t tot = __float_as_uint(s.red[15u]);
                const uint32_t chunk_gt = tot >> 16u;
                const uint32_t chunk_eq = tot & 0xFFFFu;
                const uint32_t chunk_eq_taken = (chunk_eq < eq_rem) ? chunk_eq : eq_rem;
                if ((is_gt != 0u) || (is_eq != 0u && eq_excl < eq_rem)) {
                    const uint32_t eq_before_me = (eq_excl < eq_rem) ? eq_excl : eq_rem;
                    const uint32_t dst_idx = out_base + gt_excl + eq_before_me;
                    if (dst_idx < kQwen4_35bIdxTopK + 1u) {
                        ctrl->qsa_sel_blocks[dst_idx] = b;
                    }
                    atomicOr(&mask_u32[b >> 5u], 1u << (b & 31u));
                }
                out_base += chunk_gt + chunk_eq_taken;
                eq_rem -= chunk_eq_taken;
                __syncthreads();
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
    }

    const uint32_t visible_tok = pos + 1u;
    const uint32_t raw_sel_cnt = ctrl->qsa_selected_count;
    const uint32_t sel_cnt =
        raw_sel_cnt < (kQwen4_35bIdxTopK + 1u) ? raw_sel_cnt : (kQwen4_35bIdxTopK + 1u);
    const uint32_t kv_head = cta / kQwen4_35bAttnSplits;
    const uint32_t split = cta % kQwen4_35bAttnSplits;
    const float attn_scale = 1.0f / sqrtf(256.0f);
    const uint32_t sb_begin = (split * sel_cnt) / kQwen4_35bAttnSplits;
    const uint32_t sb_end = ((split + 1u) * sel_cnt) / kQwen4_35bAttnSplits;

    if constexpr (kKvDType == KVCacheDType::BF16) {
        if (cta < 2u * kQwen4_35bAttnSplits) {
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const uint32_t qh = kv_head * 8u + warp;
            float q_reg[8];
            const bf16_t* q_ptr = q_rot + qh * 256u + lane * 8u;
#pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) q_reg[d] = bf16_ptr(q_ptr + d) * attn_scale;

            float o_reg[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float m_run = -1e30f;
            float l_run = 0.0f;

            if (slot < args.table.max_sequences) {
                const uint32_t pt = args.kv_bf16.page_tokens;
                const uint32_t* bt = args.table.block_tables +
                    static_cast<size_t>(slot) * args.table.block_table_stride;
                for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                    const uint32_t blk = ctrl->qsa_sel_blocks[sb];
                    const uint32_t tok0 = blk * args.qsa_compress_ratio;
                    if (tok0 >= visible_tok) continue;
                    const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
                        ? (visible_tok - tok0) : args.qsa_compress_ratio;
                    for (uint32_t c = 0u; c < cells; ++c) {
                        const uint32_t k_idx = tok0 + c;
                        const uint32_t pg_idx = k_idx / pt;
                        const uint32_t phys = pg_idx < args.table.block_table_stride
                            ? bt[pg_idx] : args.kv_bf16.num_pages;
                        if (phys >= args.kv_bf16.num_pages) continue;
                        const size_t base =
                            static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                            static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                            static_cast<size_t>(k_idx % pt) * args.kv_bf16.elems_per_token +
                            kv_head * 256u + lane * 8u;
                        const uint4 kw = *reinterpret_cast<const uint4*>(args.kv_bf16.k_pool + base);
                        const short* kp = reinterpret_cast<const short*>(&kw);
                        float dot = 0.0f;
#pragma unroll
                        for (uint32_t d = 0u; d < 8u; ++d) dot += q_reg[d] * bf16_short(kp[d]);
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off);

                        const float m_new = fmaxf(m_run, dot);
                        const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
                        const float p = expf(dot - m_new);
                        l_run = l_run * alpha + p;
                        m_run = m_new;

                        const uint4 vw = *reinterpret_cast<const uint4*>(args.kv_bf16.v_pool + base);
                        const short* vp = reinterpret_cast<const short*>(&vw);
#pragma unroll
                        for (uint32_t d = 0u; d < 8u; ++d) o_reg[d] = o_reg[d] * alpha + p * bf16_short(vp[d]);
                    }
                }
            }

            float* dst = attn_partials +
                ((static_cast<size_t>(qh) * kQwen4_35bAttnSplits + split) * kRotG4PartialFloats);
            if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
#pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) dst[2u + lane * 8u + d] = o_reg[d];
        }

        grid_barrier(ctrl, next_epoch, tid);

        if (cta < 16u) {
            const uint32_t reduce_qh = cta;
            const float* pbase = attn_partials +
                static_cast<size_t>(reduce_qh) * kQwen4_35bAttnSplits * kRotG4PartialFloats;
            float gm = -1e30f, gl = 0.0f, go = 0.0f;
            for (uint32_t sp = 0u; sp < kQwen4_35bAttnSplits; ++sp) {
                const float* p = pbase + static_cast<size_t>(sp) * kRotG4PartialFloats;
                const float ms = p[0], ls = p[1];
                if (ls <= 0.0f || ms <= -1e29f) continue;
                const float os = p[2u + tid];
                if (gl == 0.0f) { gm = ms; gl = ls; go = os; }
                else {
                    const float mn = fmaxf(gm, ms);
                    const float ao = expf(gm - mn), as = expf(ms - mn);
                    go = go * ao + os * as;
                    gl = gl * ao + ls * as;
                    gm = mn;
                }
            }
            attn_out[reduce_qh * 256u + tid] = gl > 0.0f ? (go / gl) : 0.0f;
        }
        grid_barrier(ctrl, next_epoch, tid);
    } else {
        if (cta < 2u * kQwen4_35bAttnSplits) {
            const uint32_t wave = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const uint32_t qh = kv_head * 8u + wave;

            float q_reg[8];
            if (slot < args.table.max_sequences) {
                const bf16_t* qp = q_rot + static_cast<size_t>(qh) * 256u + lane * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j)
                    q_reg[j] = bf16_ptr(qp + j) * rot::sign_of((lane + s.tile) * 8u + j, rot::kSaltKQ);
                rot::wht32_warp(q_reg, lane);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) q_reg[j] *= attn_scale;
            }

            float o_acc[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float m_run = -1e30f;
            float l_run = 0.0f;

            if (slot < args.table.max_sequences) {
                const uint32_t pt = args.rotg4_page_tokens;
                const uint32_t* bt = args.table.block_tables +
                    static_cast<size_t>(slot) * args.table.block_table_stride;
                const uint32_t g = lane >> 2u;
                const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
                const uint64_t sink_elems_tok = static_cast<uint64_t>(args.rotg4_kv_heads) * 256u;
                const uint64_t sink_elems_slot =
                    static_cast<uint64_t>(args.rotg4_sink_slot_tokens) * sink_elems_tok;
                const bool has_sink_pools =
                    (args.rotg4_format.sink_tokens > 0u) &&
                    (args.rotg4_page_sink_ids != nullptr) && (args.rotg4_sink_slots > 0u) &&
                    (args.k_rotg4_sink_pool != nullptr) && (args.v_rotg4_sink_pool != nullptr);

                for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                    const uint32_t blk = ctrl->qsa_sel_blocks[sb];
                    const uint32_t tok0 = blk * args.qsa_compress_ratio;
                    if (tok0 >= visible_tok) continue;
                    const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
                        ? (visible_tok - tok0) : args.qsa_compress_ratio;
                    for (uint32_t c = 0u; c < cells; ++c) {
                        const uint32_t kpos = tok0 + c;
                        const uint32_t pg_idx = kpos / pt;
                        const uint32_t tok_in_pg = kpos % pt;
                        const uint32_t phys = pg_idx < args.table.block_table_stride
                            ? bt[pg_idx] : args.rotg4_num_pages;
                        if (phys >= args.rotg4_num_pages) continue;

                        uint32_t sid = 0xFFFFFFFFu;
                        if (has_sink_pools && kpos < args.rotg4_format.sink_tokens &&
                            tok_in_pg < args.rotg4_sink_slot_tokens) {
                            sid = args.rotg4_page_sink_ids[phys];
                        }
                        const bool use_sink = has_sink_pools && (sid < args.rotg4_sink_slots);

                        float kx[8];
                        float k_svec = 1.0f;
                        uint64_t soff = 0ull;
                        uint64_t gvec = 0ull;
                        if (use_sink) {
                            soff =
                                static_cast<uint64_t>(ld.state_index) * args.rotg4_sink_slots * sink_elems_slot +
                                static_cast<uint64_t>(sid) * sink_elems_slot +
                                static_cast<uint64_t>(tok_in_pg) * sink_elems_tok +
                                static_cast<uint64_t>(kv_head) * 256u + lane * 8u;
                            uint16_t h[8];
                            __builtin_memcpy(h, args.k_rotg4_sink_pool + soff, sizeof(h));
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j)
                                kx[j] = __half2float(__ushort_as_half(h[j]));
                        } else {
                            gvec =
                                (static_cast<uint64_t>(ld.state_index) * args.rotg4_num_pages + phys) *
                                    pt * args.rotg4_kv_heads +
                                static_cast<uint64_t>(tok_in_pg) * args.rotg4_kv_heads + kv_head;
                            const uint8_t* ks = args.k_rotg4_pool + gvec * k_slot_bytes;
                            const uint64_t khdr = rot::load_rotg4_hdr(ks, k_slot_bytes);
                            const uint32_t kmode = rot::unpack_rotg4_mode(khdr);
                            k_svec = rot::unpack_rotg4_eff_svec(khdr);
                            const uint32_t rgu = rot::unpack_rotg4_rg(khdr, g);
                            const float krg = (kmode != 0u)
                                ? static_cast<float>(rgu)
                                : (static_cast<float>(rgu) * rot::kInv63);
                            const uint32_t kw4 = reinterpret_cast<const uint32_t*>(ks)[lane];
                            if (args.rotg4_format.k_bits == 5u) {
                                const uint32_t mw = reinterpret_cast<const uint32_t*>(ks + 128u)[g];
                                const uint32_t m8 = (mw >> ((lane & 3u) * 8u)) & 0xFFu;
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j)
                                    kx[j] = rot::kG5F32[((kw4 >> (j * 4u)) & 0xFu) | (((m8 >> j) & 1u) << 4u)] * krg;
                            } else if (kmode != 0u) {
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j)
                                    kx[j] = static_cast<float>(static_cast<int>((kw4 >> (j * 4u)) & 0xFu) * 2 - 15) * krg;
                            } else {
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j)
                                    kx[j] = rot::kG4F32[(kw4 >> (j * 4u)) & 0xFu] * krg;
                            }
                        }

                        float dot = 0.0f;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) dot = __fmaf_rn(q_reg[j], kx[j], dot);
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off, 32);
                        dot *= k_svec;

                        const float m_new = fmaxf(m_run, dot);
                        const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
                        const float p = expf(dot - m_new);
                        l_run = l_run * alpha + p;
                        m_run = m_new;

                        float vx[8];
                        float v_svec = 1.0f;
                        if (use_sink) {
                            uint16_t h[8];
                            __builtin_memcpy(h, args.v_rotg4_sink_pool + soff, sizeof(h));
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j)
                                vx[j] = __half2float(__ushort_as_half(h[j]));
                        } else {
                            const uint8_t* vs = args.v_rotg4_pool + gvec * 136u;
                            const uint64_t vhdr = rot::load_rotg4_hdr(vs, 136u);
                            const uint32_t vmode = rot::unpack_rotg4_mode(vhdr);
                            v_svec = rot::unpack_rotg4_eff_svec(vhdr);
                            const uint32_t rgu = rot::unpack_rotg4_rg(vhdr, g);
                            const float vrg = (vmode != 0u)
                                ? static_cast<float>(rgu)
                                : (static_cast<float>(rgu) * rot::kInv63);
                            const uint32_t vw4 = reinterpret_cast<const uint32_t*>(vs)[lane];
                            if (vmode != 0u) {
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j)
                                    vx[j] = static_cast<float>(static_cast<int>((vw4 >> (j * 4u)) & 0xFu) * 2 - 15) * vrg;
                            } else {
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j)
                                    vx[j] = rot::kG4F32[(vw4 >> (j * 4u)) & 0xFu] * vrg;
                            }
                        }

                        const float pv = p * v_svec;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j)
                            o_acc[j] = __fmaf_rn(pv, vx[j], o_acc[j] * alpha);
                    }
                }
            }

            float* dst = attn_partials +
                ((static_cast<uint64_t>(qh) * kQwen4_35bAttnSplits + split) * kRotG4PartialFloats);
            if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) dst[2u + lane * 8u + j] = o_acc[j];
        }
        grid_barrier(ctrl, next_epoch, tid);

        if (cta < 16u) {
            const uint32_t reduce_qh = cta;
            const float* pbase = attn_partials +
                static_cast<uint64_t>(reduce_qh) * kQwen4_35bAttnSplits * kRotG4PartialFloats;
            float gm = -1e30f, gl = 0.0f, go = 0.0f;
            for (uint32_t sp = 0u; sp < kQwen4_35bAttnSplits; ++sp) {
                const float* p = pbase + static_cast<size_t>(sp) * kRotG4PartialFloats;
                const float ms = p[0], ls = p[1];
                if (ls <= 0.0f || ms <= -1e29f) continue;
                const float os = p[2u + tid];
                if (gl == 0.0f) { gm = ms; gl = ls; go = os; }
                else {
                    const float mn = fmaxf(gm, ms);
                    const float ao = expf(gm - mn), as = expf(ms - mn);
                    go = go * ao + os * as;
                    gl = gl * ao + ls * as;
                    gm = mn;
                }
            }
            float val = gl > 0.0f ? (go / gl) : 0.0f;
#pragma unroll
            for (uint32_t half = 1u; half < 32u; half <<= 1u) {
                const float other = __shfl_xor(val, half, 32);
                val = ((tid & half) != 0u) ? (other - val) : (val + other);
            }
            for (uint32_t half = 32u; half < 256u; half <<= 1u) {
                s.red[tid] = val;
                __syncthreads();
                const float other = s.red[tid ^ half];
                __syncthreads();
                val = ((tid & half) != 0u) ? (other - val) : (val + other);
            }
            attn_out[reduce_qh * 256u + tid] = (val * rot::kInvSqrt256) * rot::sign_of(tid + s.tile, rot::kSaltVO);
        }
        grid_barrier(ctrl, next_epoch, tid);
    }

    if (cta < 32u) {
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        if (warp == 0u) {
            const uint32_t chunk = cta;
            const uint32_t qh = chunk >> 1u;
            const uint32_t half_off = (chunk & 1u) * 128u;
            const float* a_src = attn_out + qh * 256u + half_off + lane * 4u;
            const bf16_t* g_src = qproj + qh * 512u + 256u + half_off + lane * 4u;
            bf16_t* dst = attn_gated + qh * 256u + half_off + lane * 4u;
            auto gate4 = [&](uint32_t j) -> bf16_t {
                const float gs = 1.0f / (1.0f + __expf(-bf16_ptr(g_src + j)));
                return to_bf16(a_src[j] * gs);
            };
            const bf16_t b0 = gate4(0u);
            const bf16_t b1 = gate4(1u);
            const bf16_t b2 = gate4(2u);
            const bf16_t b3 = gate4(3u);
            dst[0] = b0;
            dst[1] = b1;
            dst[2] = b2;
            dst[3] = b3;
            const auto& w_out = args.weights[ld.w_attn3];
            if (w_out.encoding != kEncBf16) {
                const uint16_t* suh =
                    static_cast<const uint16_t*>(w_out.exl3_suh) + chunk * 128u + lane * 4u;
                float qsc = 0.0f;
                const uint32_t packed = quantize_128_chunk(
                    bf16_ptr(&b0) * f16_bits_to_f32(suh[0]),
                    bf16_ptr(&b1) * f16_bits_to_f32(suh[1]),
                    bf16_ptr(&b2) * f16_bits_to_f32(suh[2]),
                    bf16_ptr(&b3) * f16_bits_to_f32(suh[3]),
                    lane, qsc, true);
                uint32_t* q_codes = reinterpret_cast<uint32_t*>(sc + kQwen4_35bScratchOffQCodes);
                float* q_scales = reinterpret_cast<float*>(sc + kQwen4_35bScratchOffQScales);
                q_codes[chunk * 32u + lane] = packed;
                if (lane == 0u) q_scales[chunk] = qsc;
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ bool better_router(float av, int32_t ai, float bv, int32_t bi) {
    return av > bv || (av == bv && ai < bi);
}

__device__ __forceinline__ void run_moe_router_and_prequant_shared(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    const bf16_t* post_norm,
    uint32_t* q_codes_u32,
    float* q_scales,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4SharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t sub = warp >> 2u;
    const uint32_t sub_w = warp & 3u;
    if (cta < 128u) {
        const uint32_t e = cta * 2u + sub;
        const bf16_t* wr = static_cast<const bf16_t*>(args.weights[ld.w_router].device_ptr) +
                           static_cast<uint64_t>(e) * kH;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
            const uint32_t c = sub_w * 512u + u * 256u + lane * 8u;
            const short8_t wv = *reinterpret_cast<const short8_t*>(wr + c);
            const short8_t xv = *reinterpret_cast<const short8_t*>(post_norm + c);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc += bf16_short(wv[j]) * bf16_short(xv[j]);
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) s.red[warp] = acc;
        __syncthreads();
        if (tid < 2u) {
            const uint32_t b = tid * 4u;
            ctrl->router_logits[cta * 2u + tid] = s.red[b] + s.red[b + 1u] + s.red[b + 2u] + s.red[b + 3u];
        }
    }
    if (cta == 0u && warp == 0u) {
        const bf16_t* ws = static_cast<const bf16_t*>(args.weights[ld.w_shared_gate].device_ptr);
        float sg_acc = 0.0f;
        for (uint32_t c = lane * 8u; c < kH; c += 256u) {
            const short8_t wv = *reinterpret_cast<const short8_t*>(ws + c);
            const short8_t xv = *reinterpret_cast<const short8_t*>(post_norm + c);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) sg_acc += bf16_short(wv[j]) * bf16_short(xv[j]);
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) sg_acc += __shfl_down(sg_acc, off, 32);
        if (lane == 0u) ctrl->shared_logit = sg_acc;
    } else if (cta >= 1u && cta <= 4u) {
        const bool is_up = (cta > 2u);
        const auto& sw = args.weights[is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj];
        if (sw.encoding != kEncBf16) {
            const uint32_t kc = ((cta - 1u) & 1u) * 8u + warp;
            const uint32_t slot_off = (is_up ? 16u : 0u) + kc;
            const uint16_t* suh = static_cast<const uint16_t*>(sw.exl3_suh);
            quantize_128_chunk_suh(post_norm, nullptr, suh, kc, lane, true,
                                   q_codes_u32 + slot_off * 32u, q_scales + slot_off);
        }
    }
    grid_barrier_reset_queues(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void run_moe_top8_select(
    const Qwen4_35bMegakernelArgs& args,
    Qwen4_35bCtrl* ctrl,
    Qwen4SharedMem&,
    uint32_t tid) {
    if (tid < 32u) {
        const uint32_t lane = tid;
        float v[8];
        uint32_t non_finite = 0u;
        float best = -INFINITY;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t e = lane + i * 32u;
            const float raw = ctrl->router_logits[e];
            if (!isfinite(raw)) ++non_finite;
            const float x = isfinite(raw) ? raw : -INFINITY;
            v[i] = x;
            if (x > best) best = x;
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            non_finite += __shfl_xor(non_finite, off, 32);
            best = fmaxf(best, __shfl_xor(best, off, 32));
        }
        if (non_finite != 0u && lane == 0u && args.error_word != nullptr) {
            atomicCAS(args.error_word,
                      static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                      static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR));
        }
        if (!isfinite(best)) best = 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            v[i] = expf(v[i] - best);
            sum += v[i];
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) sum += __shfl_xor(sum, off, 32);
        const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) v[i] *= inv_sum;

        int32_t win_idx[kTopK];
        float win_val[kTopK];
#pragma unroll
        for (uint32_t j = 0u; j < kTopK; ++j) {
            float lv = -1.0f;
            int32_t li = static_cast<int32_t>(kE);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const int32_t e = static_cast<int32_t>(lane + i * 32u);
                if (better_router(v[i], e, lv, li)) {
                    lv = v[i];
                    li = e;
                }
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                const float ov = __shfl_xor(lv, off, 32);
                const int32_t oi = __shfl_xor(li, off, 32);
                if (better_router(ov, oi, lv, li)) {
                    lv = ov;
                    li = oi;
                }
            }
            if (lane == 0u) {
                win_idx[j] = li;
                win_val[j] = lv;
            }
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i)
                if (static_cast<int32_t>(lane + i * 32u) == li) v[i] = -1.0f;
        }
        if (lane == 0u) {
            float sel_sum = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < kTopK; ++j) sel_sum += win_val[j];
#pragma unroll
            for (uint32_t j = 0u; j < kTopK; ++j) {
                ctrl->sel_expert[j] = win_idx[j];
                ctrl->sel_weight[j] = sel_sum > 0.0f ? (win_val[j] / sel_sum) : 0.0f;
            }
            for (uint32_t i = 1u; i < kTopK; ++i) {
                const int32_t key_e = ctrl->sel_expert[i];
                const float key_w = ctrl->sel_weight[i];
                int32_t j = static_cast<int32_t>(i) - 1;
                while (j >= 0 && ctrl->sel_expert[j] > key_e) {
                    ctrl->sel_expert[j + 1] = ctrl->sel_expert[j];
                    ctrl->sel_weight[j + 1] = ctrl->sel_weight[j];
                    --j;
                }
                ctrl->sel_expert[j + 1] = key_e;
                ctrl->sel_weight[j + 1] = key_w;
            }
        }
    }
}

__device__ __forceinline__ void rmsnorm_2048_from_regs(
    const float (&xv0)[4],
    const float (&xv1)[4],
    const short4_t& wv0,
    const short4_t& wv1,
    bf16_t* normed,
    uint32_t b0,
    uint32_t b1,
    float eps,
    Qwen4SharedMem& s,
    uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const float sum0 = xv0[0] * xv0[0] + xv0[2] * xv0[2] + xv1[0] * xv1[0] + xv1[2] * xv1[2];
    const float sum1 = xv0[1] * xv0[1] + xv0[3] * xv0[3] + xv1[1] * xv1[1] + xv1[3] * xv1[3];
    float wave_sum = sum0 + sum1;
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) wave_sum += __shfl_down(wave_sum, off, 32);
    if (lane == 0u) s.red[wave] = wave_sum;
    __syncthreads();
    if (wave == 0u) {
        float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
        if (lane == 0u) s.red[0] = rsqrtf(bsum / static_cast<float>(kH) + eps);
    }
    __syncthreads();
    const float inv = s.red[0];
    short4_t ov0, ov1;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        ov0[j] = static_cast<short>(to_bf16((xv0[j] * inv) * (1.0f + bf16_short(wv0[j]))).data);
        ov1[j] = static_cast<short>(to_bf16((xv1[j] * inv) * (1.0f + bf16_short(wv1[j]))).data);
    }
    *reinterpret_cast<short4_t*>(normed + b0) = ov0;
    *reinterpret_cast<short4_t*>(normed + b1) = ov1;
}

template <KVCacheDType kKvDType>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void qwen4_35b_decode_megakernel_kernel(
    Qwen4_35bMegakernelArgs in_args) {
    const uint32_t tid = threadIdx.x;

    __shared__ Qwen4SharedMem s;
    static_assert(sizeof(Qwen4_35bMegakernelArgs) % 4u == 0u, "args size multiple of 4");
    static_assert(sizeof(Qwen4_35bLayerDesc) % 4u == 0u, "ld size multiple of 4");
    static_assert(sizeof(Qwen4_35bLayerDesc) <= kThreads * 4u, "ld fits one warp copy pass");
    if (tid == 0u) {
        *reinterpret_cast<Qwen4_35bMegakernelArgs*>(s.args_buf) = in_args;
        s.base_epoch = __scoped_atomic_load_n(&in_args.ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.cta_lds = blockIdx.x;
    }
    __syncthreads();
    uint64_t& next_epoch = s.base_epoch;

    const Qwen4_35bMegakernelArgs& args =
        *reinterpret_cast<const Qwen4_35bMegakernelArgs*>(s.args_buf);
    const Qwen4_35bLayerDesc& ld =
        *reinterpret_cast<const Qwen4_35bLayerDesc*>(s.ld_buf);
    auto sc_bf16 = [&](uint32_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(args.scratch + off);
    };
    auto sc_qc = [&]() -> uint32_t* {
        return reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bScratchOffQCodes);
    };
    auto sc_qs = [&]() -> float* {
        return reinterpret_cast<float*>(args.scratch + kQwen4_35bScratchOffQScales);
    };

    {
        const int32_t tok = args.token_ids[0];
        const auto& ew = args.weights[args.w_embed];
        const bool is_int8_w32 = (ew.encoding == kEncInt8W32);
        const bool has_table = is_int8_w32
            ? (ew.codes != nullptr && ew.scales != nullptr)
            : (ew.encoding == kEncBf16 && ew.device_ptr != nullptr);
        const bool tok_valid =
            has_table && tok >= 0 && static_cast<uint32_t>(tok) < ew.rows;
        if (!tok_valid) {
            if (blockIdx.x == 0u && tid == 0u && args.error_word != nullptr) {
                atomicCAS(args.error_word,
                          static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                          static_cast<uint32_t>(::shelf::runtime::ProgramStatus::INVALID_BINDING));
            }
            if (blockIdx.x < 8u && args.final_hidden_out != nullptr) {
                args.final_hidden_out[blockIdx.x * kThreads + tid] = bf16_t{0};
            }
            if (blockIdx.x < 32u && args.wide_hidden_out != nullptr) {
                args.wide_hidden_out[blockIdx.x * kThreads + tid] = bf16_t{0};
            }
            return;
        }
        if (blockIdx.x < 8u) {
            const uint32_t c = blockIdx.x * kThreads + tid;
            bf16_t val{};
            if (is_int8_w32) {
                const size_t codes_stride =
                    ew.codes_row_stride_bytes != 0u ? ew.codes_row_stride_bytes : kH;
                const size_t scale_stride_bytes =
                    ew.scale_row_stride_bytes != 0u ? ew.scale_row_stride_bytes : ((kH >> 5u) * 2u);
                const int8_t* row_codes =
                    static_cast<const int8_t*>(ew.codes) + static_cast<size_t>(tok) * codes_stride;
                const uint16_t* row_scales = reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(ew.scales) + static_cast<size_t>(tok) * scale_stride_bytes);
                val = to_bf16(static_cast<float>(row_codes[c]) * f16_bits_to_f32(row_scales[c >> 5u]));
            } else {
                const bf16_t* src = static_cast<const bf16_t*>(ew.device_ptr) + static_cast<size_t>(tok) * kH;
                val = src[c];
            }
            bf16_t* hyper_a = sc_bf16(kQwen4_35bScratchOffHyperA);
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) hyper_a[h * kH + c] = val;
        } else if (blockIdx.x == 8u && tid < 32u) {
            const uint32_t pos0 = args.positions != nullptr ? args.positions[0] : 0u;
            const uint32_t rope_pos0 = args.rope_positions != nullptr ? args.rope_positions[0] : pos0;
            const double freq = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                ? args.rope_inv_freq[tid]
                : 1.0 / pow(static_cast<double>(args.rope_theta), static_cast<double>(tid) / 32.0);
            double sn = 0.0, cs = 0.0;
            sincos(static_cast<double>(rope_pos0) * freq, &sn, &cs);
            args.ctrl->qsa_rope_cos[tid] = static_cast<float>(cs) * args.rope_attention_factor;
            args.ctrl->qsa_rope_sin[tid] = static_cast<float>(sn) * args.rope_attention_factor;
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    uint32_t h_cur_off = kQwen4_35bScratchOffHyperA;
    uint32_t h_nxt_off = kQwen4_35bScratchOffHyperB;
    bool skip_next_hc_rmsnorm = false;
    constexpr uint32_t kExtPleIn = 0xFFFFFFFEu;
    constexpr uint32_t kExtFinalOut = 0xFFFFFFFDu;

    for (uint32_t li = 0u; li <= args.layer_count; ++li) {
        const bool is_final_mixer = (li == args.layer_count);
        if (tid < sizeof(Qwen4_35bLayerDesc) / 4u) {
            const uint32_t* src_ld = reinterpret_cast<const uint32_t*>(
                args.layers + (is_final_mixer ? 0u : li));
            reinterpret_cast<uint32_t*>(s.ld_buf)[tid] = src_ld[tid];
        }
        if (tid == 0u) s.cta_lds = blockIdx.x;
        __syncthreads();
        uint32_t pc = is_final_mixer ? 11u : (ld.has_ple != 0u && args.ple_external != nullptr ? 0u : 3u);
        bool skip_hc_mix = false;
        bool skip_mlp_rmsnorm = false;

        for (;;) {
            uint32_t tid_pc = tid;
            uint32_t cta_pc = s.cta_lds;
            asm("" : "+v"(tid_pc), "+v"(cta_pc));
            {
            const uint32_t tid = tid_pc;
            const uint32_t cta = cta_pc;
            const uint32_t slot = args.slots != nullptr ? args.slots[0] : 0u;
            const uint32_t pos = args.positions != nullptr ? args.positions[0] : 0u;
            GemmMode gemm_mode = kGemmNone;
            uint32_t w_idx = runtime::kNoWeight;
            uint32_t lin_in_off = 0u;
            uint32_t lin_out_off = 0u;
            uint32_t pq_count = 0u;
            bool skip_gemm = false;

            switch (pc) {
                case 0u:
                    skip_next_hc_rmsnorm = false;
                    pq_count = 32u;
                    lin_in_off = kExtPleIn;
                    gemm_mode = kGemmLinearPack;
                    break;
                case 2u:
                    run_ple_tail(args, ld, sc_bf16(h_cur_off), sc_bf16(h_nxt_off),
                                 args.ctrl, next_epoch, s, cta, tid, slot);
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    pc = 3u;
                    continue;
                case 3u:
                    if (!skip_next_hc_rmsnorm) {
                        rmsnorm_groups_bf16_all_ctas(
                            sc_bf16(h_cur_off),
                            static_cast<const bf16_t*>(args.params[ld.p_attn_hc_norm].device_ptr),
                            sc_bf16(kQwen4_35bScratchOffNormed),
                            kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);
                    }
                    skip_next_hc_rmsnorm = false;
                    hc_inject_partials(args.weights[ld.w_attn_hc_inject],
                                       sc_bf16(kQwen4_35bScratchOffNormed), sc_qs(), s, cta, tid);
                    pq_count = is_hc_fast_enc(args.weights[ld.w_attn_hc_down].encoding) ? 0u : 64u;
                    w_idx = ld.w_attn_hc_down;
                    lin_in_off = kQwen4_35bScratchOffNormed;
                    lin_out_off = kQwen4_35bScratchOffHcLow;
                    gemm_mode = kGemmLinear;
                    break;
                case 4u:
                    w_idx = ld.w_attn_hc_up;
                    lin_in_off = kQwen4_35bScratchOffHcLow;
                    lin_out_off = kQwen4_35bScratchOffHcUp;
                    gemm_mode = kGemmLinear;
                    break;
                case 5u: {
                    if (!skip_hc_mix) {
                        const bool inject_from_scales =
                            is_hc_fast_enc(args.weights[ld.w_attn_hc_down].encoding) &&
                            args.weights[ld.w_attn_hc_down].rows == 256u &&
                            args.weights[ld.w_attn_hc_down].cols == 8192u &&
                            args.weights[ld.w_attn_hc_up].encoding == kEncBf16;
                        hc_mix_reduce(inject_from_scales, sc_qs(), sc_bf16(kQwen4_35bScratchOffInject),
                                      sc_bf16(kQwen4_35bScratchOffHcUp),
                                      sc_bf16(kQwen4_35bScratchOffNormed),
                                      sc_bf16(kQwen4_35bScratchOffMixed),
                                      args.ctrl, next_epoch, cta, tid);
                    }
                    skip_hc_mix = false;
                    const bf16_t* mixed = sc_bf16(kQwen4_35bScratchOffMixed);
                    lin_in_off = kQwen4_35bScratchOffMixed;
                    const uint32_t warp = tid >> 5u;
                    const uint32_t lane = tid & 31u;
                    if (ld.is_gdn) {
                        if (cta >= 4u && cta < 68u) {
                            const uint32_t idx_ab = cta - 4u;
                            const bool is_a = (idx_ab >= 32u);
                            const uint32_t row = idx_ab & 31u;
                            const auto& abw = args.weights[is_a ? ld.w_attn3 : ld.w_attn2];
                            const bf16_t* wrow = static_cast<const bf16_t*>(abw.device_ptr) +
                                                 static_cast<uint64_t>(row) * kH;
                            const uint32_t c = warp * 256u + lane * 8u;
                            const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
                            const short8_t xv = *reinterpret_cast<const short8_t*>(mixed + c);
                            float acc = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) acc += bf16_short(wv[j]) * bf16_short(xv[j]);
#pragma unroll
                            for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                            if (lane == 0u) s.red[warp] = acc;
                            __syncthreads();
                            if (warp == 0u) {
                                float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                                if (lane == 0u) {
                                    sc_bf16(kQwen4_35bOffGdnAB +
                                            (is_a ? kQwen4_35bGdnValHeads * sizeof(bf16_t) : 0u))[row] =
                                        to_bf16(bsum);
                                }
                            }
                        }
                        pq_count = 32u;
                        gemm_mode = kGemmLinearPack;
                    } else {
                        pq_count = 64u;
                        gemm_mode = kGemmLinearPack;
                    }
                    break;
                }
                case 9u:
                    if (ld.is_gdn) {
                        run_gdn_core(args, ld, args.ctrl, next_epoch, s, cta, tid, slot);
                        w_idx = ld.w_attn4;
                        lin_in_off = kQwen4_35bOffGdnGated;
                    } else {
                        run_qsa_core<kKvDType>(args, ld, args.ctrl, next_epoch, s, cta, tid, slot, pos);
                        w_idx = ld.w_attn3;
                        lin_in_off = kQwen4_35bOffQsaAttnGated;
                    }
                    lin_out_off = kQwen4_35bScratchOffSublayer;
                    gemm_mode = kGemmLinear;
                    break;
                case 10u: {
                    if (cta < kHc) {
                        const uint32_t h = cta;
                        const bf16_t* raw = sc_bf16(h_cur_off) + h * kH;
                        const bf16_t* sublayer = sc_bf16(kQwen4_35bScratchOffSublayer);
                        const bf16_t* inj = sc_bf16(kQwen4_35bScratchOffInject);
                        bf16_t* nxt = sc_bf16(h_nxt_off) + h * kH;
                        const bf16_t* nw =
                            static_cast<const bf16_t*>(args.params[ld.p_mlp_hc_norm].device_ptr) + h * kH;
                        bf16_t* normed = sc_bf16(kQwen4_35bScratchOffNormed) + h * kH;
                        const float inj_h = bf16_ptr(inj + h);
                        const uint32_t b0 = tid * 4u;
                        const uint32_t b1 = b0 + kThreads * 4u;
                        const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + b0);
                        const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + b1);
                        const short4_t sub0 = *reinterpret_cast<const short4_t*>(sublayer + b0);
                        const short4_t sub1 = *reinterpret_cast<const short4_t*>(sublayer + b1);
                        const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                        const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                        float xv0[4], xv1[4];
                        short4_t n0, n1;
#pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + bf16_short(sub0[j]) * inj_h);
                            const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + bf16_short(sub1[j]) * inj_h);
                            n0[j] = static_cast<short>(a0.data);
                            n1[j] = static_cast<short>(a1.data);
                            xv0[j] = bf16_ptr(&a0);
                            xv1[j] = bf16_ptr(&a1);
                        }
                        *reinterpret_cast<short4_t*>(nxt + b0) = n0;
                        *reinterpret_cast<short4_t*>(nxt + b1) = n1;
                        rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, b0, b1, args.eps, s, tid);
                    }
                    grid_barrier(args.ctrl, next_epoch, tid);
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    skip_mlp_rmsnorm = true;
                    pc = 11u;
                    continue;
                }
                case 11u: {
                    if (is_final_mixer && args.wide_hidden_out != nullptr &&
                        !skip_next_hc_rmsnorm && cta < 32u) {
                        args.wide_hidden_out[cta * kThreads + tid] =
                            sc_bf16(h_cur_off)[cta * kThreads + tid];
                    }
                    const uint32_t pn = is_final_mixer ? args.p_mixer_norm : ld.p_mlp_hc_norm;
                    if (!skip_mlp_rmsnorm && !skip_next_hc_rmsnorm) {
                        rmsnorm_groups_bf16_all_ctas(
                            sc_bf16(h_cur_off),
                            static_cast<const bf16_t*>(args.params[pn].device_ptr),
                            sc_bf16(kQwen4_35bScratchOffNormed),
                            kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);
                    }
                    skip_mlp_rmsnorm = false;
                    skip_next_hc_rmsnorm = false;
                    const uint32_t w_dn = is_final_mixer ? args.w_mixer_down : ld.w_mlp_hc_down;
                    if (!is_final_mixer) {
                        hc_inject_partials(args.weights[ld.w_mlp_hc_inject],
                                           sc_bf16(kQwen4_35bScratchOffNormed), sc_qs(), s, cta, tid);
                    }
                    pq_count = is_hc_fast_enc(args.weights[w_dn].encoding) ? 0u : 64u;
                    w_idx = w_dn;
                    lin_in_off = kQwen4_35bScratchOffNormed;
                    lin_out_off = kQwen4_35bScratchOffHcLow;
                    gemm_mode = kGemmLinear;
                    break;
                }
                case 12u:
                    w_idx = is_final_mixer ? args.w_mixer_up : ld.w_mlp_hc_up;
                    lin_in_off = kQwen4_35bScratchOffHcLow;
                    lin_out_off = kQwen4_35bScratchOffHcUp;
                    gemm_mode = kGemmLinear;
                    break;
                case 13u: {
                    if (!skip_hc_mix) {
                        const bool inject_from_scales =
                            !is_final_mixer &&
                            is_hc_fast_enc(args.weights[ld.w_mlp_hc_down].encoding) &&
                            args.weights[ld.w_mlp_hc_down].rows == 256u &&
                            args.weights[ld.w_mlp_hc_down].cols == 8192u &&
                            args.weights[ld.w_mlp_hc_up].encoding == kEncBf16;
                        hc_mix_reduce(inject_from_scales, sc_qs(), sc_bf16(kQwen4_35bScratchOffInject),
                                      sc_bf16(kQwen4_35bScratchOffHcUp),
                                      sc_bf16(kQwen4_35bScratchOffNormed),
                                      is_final_mixer ? args.final_hidden_out : sc_bf16(kQwen4_35bScratchOffMixed),
                                      args.ctrl, next_epoch, cta, tid);
                    }
                    skip_hc_mix = false;
                    if (is_final_mixer) {
                        gemm_mode = kGemmNone;
                        pc = 99u;
                        break;
                    }
                    run_moe_router_and_prequant_shared(
                        args, ld, sc_bf16(kQwen4_35bScratchOffMixed), sc_qc(), sc_qs(),
                        args.ctrl, next_epoch, s, cta, tid);
                    gemm_mode = kGemmMoeSharedP1;
                    break;
                }
                case 14u: {
                    const bool shared_split8 =
                        args.weights[ld.w_shared_gate_proj].encoding != kEncBf16 &&
                        args.weights[ld.w_shared_up_proj].encoding != kEncBf16 &&
                        args.weights[ld.w_shared_gate_proj].rows == 512u &&
                        args.weights[ld.w_shared_gate_proj].cols == 2048u &&
                        args.weights[ld.w_shared_up_proj].rows == 512u &&
                        args.weights[ld.w_shared_up_proj].cols == 2048u;
                    pq_count = shared_split8 ? 256u : 260u;
                    gemm_mode = kGemmMoeP1;
                    break;
                }
                case 15u: {
                    const bool shared_split8 =
                        args.weights[ld.w_shared_gate_proj].encoding != kEncBf16 &&
                        args.weights[ld.w_shared_up_proj].encoding != kEncBf16 &&
                        args.weights[ld.w_shared_gate_proj].rows == 512u &&
                        args.weights[ld.w_shared_gate_proj].cols == 2048u &&
                        args.weights[ld.w_shared_up_proj].rows == 512u &&
                        args.weights[ld.w_shared_up_proj].cols == 2048u;
                    const bool routed_split2 =
                        shared_split8 &&
                        args.weights[ld.w_gate_experts].encoding != kEncBf16 &&
                        args.weights[ld.w_up_experts].encoding != kEncBf16 &&
                        args.weights[ld.w_gate_experts].rows == 512u &&
                        args.weights[ld.w_gate_experts].cols == 2048u &&
                        args.weights[ld.w_up_experts].rows == 512u &&
                        args.weights[ld.w_up_experts].cols == 2048u;
                    if (routed_split2) {
                        const float* yprime_split =
                            reinterpret_cast<const float*>(args.scratch + kQwen4_35bScratchOffYprime);
                        if (cta < 32u) {
                            const uint32_t slot_k = cta >> 2u;
                            const uint32_t kc = cta & 3u;
                            const uint32_t exp_id = static_cast<uint32_t>(args.ctrl->sel_expert[slot_k]);
                            if (tid < 128u) {
                                s.u.exl3.accum[tid] =
                                    yprime_split[(slot_k * 16u + kc) * 128u + tid] +
                                    yprime_split[(slot_k * 16u + 4u + kc) * 128u + tid];
                                s.u.exl3.accum[128u + tid] =
                                    yprime_split[(slot_k * 16u + 8u + kc) * 128u + tid] +
                                    yprime_split[(slot_k * 16u + 12u + kc) * 128u + tid];
                            }
                            __syncthreads();
                            const uint32_t warp = tid >> 5u;
                            const uint32_t lane = tid & 31u;
                            const bool down_is_bf16 =
                                (args.weights[ld.w_down_experts].encoding == kEncBf16);
                            float gate_f[4]{};
                            if (warp < 2u) {
                                const bool is_up = (warp == 1u);
                                const auto& rw = args.weights[is_up ? ld.w_up_experts : ld.w_gate_experts];
                                const uint16_t* svh = reinterpret_cast<const uint16_t*>(
                                    static_cast<const uint8_t*>(rw.exl3_svh) +
                                    static_cast<uint64_t>(exp_id) * rw.exl3_svh_batch_stride_bytes) +
                                    kc * 128u;
                                const float* src_yp = s.u.exl3.accum + (is_up ? 128u : 0u);
                                float v0 = src_yp[lane * 4u + 0u];
                                float v1 = src_yp[lane * 4u + 1u];
                                float v2 = src_yp[lane * 4u + 2u];
                                float v3 = src_yp[lane * 4u + 3u];
                                exl3_detail::fwht128(v0, v1, v2, v3, lane);
                                const bf16_t b0 = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh[lane * 4u + 0u]));
                                const bf16_t b1 = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh[lane * 4u + 1u]));
                                const bf16_t b2 = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh[lane * 4u + 2u]));
                                const bf16_t b3 = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh[lane * 4u + 3u]));
                                if (down_is_bf16) {
                                    bf16_t* dst_r = sc_bf16(is_up ? kQwen4_35bOffMoeRoutedUp : kQwen4_35bOffMoeRoutedGate) +
                                        slot_k * kI + kc * 128u;
                                    dst_r[lane * 4u + 0u] = b0;
                                    dst_r[lane * 4u + 1u] = b1;
                                    dst_r[lane * 4u + 2u] = b2;
                                    dst_r[lane * 4u + 3u] = b3;
                                } else if (!is_up) {
                                    gate_f[0] = bf16_ptr(&b0);
                                    gate_f[1] = bf16_ptr(&b1);
                                    gate_f[2] = bf16_ptr(&b2);
                                    gate_f[3] = bf16_ptr(&b3);
                                } else {
                                    s.red[lane * 4u + 0u] = bf16_ptr(&b0);
                                    s.red[lane * 4u + 1u] = bf16_ptr(&b1);
                                    s.red[lane * 4u + 2u] = bf16_ptr(&b2);
                                    s.red[lane * 4u + 3u] = bf16_ptr(&b3);
                                }
                            }
                            __syncthreads();
                            if (!down_is_bf16 && warp == 0u) {
                                const auto& dw = args.weights[ld.w_down_experts];
                                const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                                    static_cast<const uint8_t*>(dw.exl3_suh) +
                                    static_cast<uint64_t>(exp_id) * dw.exl3_suh_batch_stride_bytes) +
                                    kc * 128u + lane * 4u;
                                auto swi = [&](uint32_t j) -> float {
                                    const float g = gate_f[j];
                                    const float u = s.red[lane * 4u + j];
                                    const float a = __bfloat162float(
                                        __float2bfloat16(u * (g / (1.0f + __expf(-g)))));
                                    return a * f16_bits_to_f32(suh[j]);
                                };
                                float qsc = 0.0f;
                                const uint32_t packed = quantize_128_chunk(
                                    swi(0u), swi(1u), swi(2u), swi(3u), lane, qsc, false);
                                sc_qc()[cta * 32u + lane] = packed;
                                if (lane == 0u) sc_qs()[cta] = qsc;
                            }
                        } else if (cta < 48u) {
                            const uint32_t task_nb = cta - 32u;
                            const auto& sw = args.weights[ld.w_shared_down_proj];
                            const bf16_t* task_in = sc_bf16(kQwen4_35bOffMoeSharedGate);
                            const bf16_t* task_up = sc_bf16(kQwen4_35bOffMoeSharedUp);
                            bf16_t* task_out = sc_bf16(kQwen4_35bOffMoeSharedOut);
                            if (sw.encoding == kEncBf16) {
                                const uint32_t tn = sw.rows;
                                const uint32_t tk = sw.cols;
                                const bf16_t* wbase = static_cast<const bf16_t*>(sw.device_ptr);
                                const uint32_t warp = tid >> 5u;
                                const uint32_t lane = tid & 31u;
                                for (uint32_t r = task_nb * 128u + warp; r < (task_nb + 1u) * 128u && r < tn; r += 8u) {
                                    const bf16_t* wrow = wbase + static_cast<uint64_t>(r) * tk;
                                    float acc = 0.0f;
                                    for (uint32_t c = lane * 8u; c < tk; c += 256u) {
                                        const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            const float gv = bf16_ptr(task_in + c + j);
                                            const float xval = __bfloat162float(
                                                __float2bfloat16(bf16_ptr(task_up + c + j) * (gv / (1.0f + expf(-gv)))));
                                            acc += bf16_short(wv[j]) * xval;
                                        }
                                    }
#pragma unroll
                                    for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                                    if (lane == 0u) task_out[r] = to_bf16(acc);
                                }
                                __syncthreads();
                            } else {
                                const uint32_t warp = tid >> 5u;
                                const uint32_t lane = tid & 31u;
                                if (warp < 4u) {
                                    const uint16_t* suh = static_cast<const uint16_t*>(sw.exl3_suh);
                                    quantize_128_chunk_suh(
                                        task_in, task_up, suh, warp, lane, true,
                                        s.u.exl3.shared_q_codes + warp * 32u,
                                        s.u.exl3.shared_q_scales + warp);
                                }
                                __syncthreads();
                                const uint32_t* tbase = nullptr;
                                uint32_t rate_x2 = 0u, local_nt = 0u;
                                resolve_exl3_expert_block(sw, 0u, task_nb, tbase, rate_x2, local_nt);
                                gemm_exl3_prequant_f32(
                                    true, tbase, rate_x2, local_nt,
                                    s.u.exl3.shared_q_codes, s.u.exl3.shared_q_scales,
                                    sw.rows, sw.cols, 0u, sw.cols >> 7u, s.u.exl3.accum, tid);
                                const uint16_t* svh = static_cast<const uint16_t*>(sw.exl3_svh);
                                rotate_out_128_bf16(s.u.exl3.accum, svh + task_nb * 128u,
                                                    task_out + task_nb * 128u, tid);
                            }
                        }
                        grid_barrier(args.ctrl, next_epoch, tid);
                    } else if (args.weights[ld.w_down_experts].encoding != kEncBf16) {
                        pq_count = 32u;
                    }
                    gemm_mode = kGemmMoeP2;
                    break;
                }
                case 16u: {
                    bf16_t* routed_out = sc_bf16(kQwen4_35bOffMoeRoutedOut);
                    bf16_t* shared_out = sc_bf16(kQwen4_35bOffMoeSharedOut);
                    bf16_t* h_cur = sc_bf16(h_cur_off);
                    bf16_t* h_nxt = sc_bf16(h_nxt_off);
                    const bf16_t* inj = sc_bf16(kQwen4_35bScratchOffInject);
                    const bool next_is_final = (li + 1u == args.layer_count);
                    const bool next_has_ple =
                        !next_is_final &&
                        (args.layers[li + 1u].has_ple != 0u && args.ple_external != nullptr);
                    if (!next_has_ple) {
                        if (cta < kHc) {
                            const uint32_t h = cta;
                            const uint32_t b0 = tid * 4u;
                            const uint32_t b1 = b0 + kThreads * 4u;
                            float acc0[4]{0.f, 0.f, 0.f, 0.f};
                            float acc1[4]{0.f, 0.f, 0.f, 0.f};
                            for (uint32_t e = 0u; e < kTopK; ++e) {
                                const float ew = args.ctrl->sel_weight[e];
                                const short4_t r0 =
                                    *reinterpret_cast<const short4_t*>(routed_out + e * kH + b0);
                                const short4_t r1 =
                                    *reinterpret_cast<const short4_t*>(routed_out + e * kH + b1);
#pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    acc0[j] = __fmaf_rn(ew, bf16_short(r0[j]), acc0[j]);
                                    acc1[j] = __fmaf_rn(ew, bf16_short(r1[j]), acc1[j]);
                                }
                            }
                            const float sg_bf =
                                __bfloat162float(__float2bfloat16(args.ctrl->shared_logit));
                            const float sg = 1.0f / (1.0f + __expf(-sg_bf));
                            const short4_t sh0 = *reinterpret_cast<const short4_t*>(shared_out + b0);
                            const short4_t sh1 = *reinterpret_cast<const short4_t*>(shared_out + b1);
                            const short4_t raw0 =
                                *reinterpret_cast<const short4_t*>(h_cur + h * kH + b0);
                            const short4_t raw1 =
                                *reinterpret_cast<const short4_t*>(h_cur + h * kH + b1);
                            const uint32_t next_pn = next_is_final
                                ? args.p_mixer_norm
                                : args.layers[li + 1u].p_attn_hc_norm;
                            const bf16_t* nw =
                                static_cast<const bf16_t*>(args.params[next_pn].device_ptr) + h * kH;
                            const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                            const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                            const float inj_h = bf16_ptr(inj + h);
                            float xv0[4], xv1[4];
                            short4_t n0, n1;
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const bf16_t s0 =
                                    to_bf16(__fmaf_rn(sg, bf16_short(sh0[j]), acc0[j]));
                                const bf16_t s1 =
                                    to_bf16(__fmaf_rn(sg, bf16_short(sh1[j]), acc1[j]));
                                const bf16_t a0 =
                                    to_bf16(bf16_short(raw0[j]) + bf16_ptr(&s0) * inj_h);
                                const bf16_t a1 =
                                    to_bf16(bf16_short(raw1[j]) + bf16_ptr(&s1) * inj_h);
                                n0[j] = static_cast<short>(a0.data);
                                n1[j] = static_cast<short>(a1.data);
                                xv0[j] = bf16_ptr(&a0);
                                xv1[j] = bf16_ptr(&a1);
                            }
                            *reinterpret_cast<short4_t*>(h_nxt + h * kH + b0) = n0;
                            *reinterpret_cast<short4_t*>(h_nxt + h * kH + b1) = n1;
                            if (next_is_final && args.wide_hidden_out != nullptr) {
                                *reinterpret_cast<short4_t*>(args.wide_hidden_out + h * kH + b0) = n0;
                                *reinterpret_cast<short4_t*>(args.wide_hidden_out + h * kH + b1) = n1;
                            }
                            bf16_t* normed = sc_bf16(kQwen4_35bScratchOffNormed) + h * kH;
                            rmsnorm_2048_from_regs(
                                xv0, xv1, wv0, wv1, normed, b0, b1, args.eps, s, tid);
                        }
                        skip_next_hc_rmsnorm = true;
                    } else {
                        if (cta < 8u) {
                            const uint32_t f = cta * kThreads + tid;
                            float acc = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < kTopK; ++j)
                                acc = __fmaf_rn(args.ctrl->sel_weight[j], bf16_ptr(routed_out + j * kH + f), acc);
                            const float sg_bf = __bfloat162float(__float2bfloat16(args.ctrl->shared_logit));
                            const float sg = 1.0f / (1.0f + __expf(-sg_bf));
                            acc = __fmaf_rn(sg, bf16_ptr(shared_out + f), acc);
                            const bf16_t sub_bf = to_bf16(acc);
                            const float sub_f = bf16_ptr(&sub_bf);
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h) {
                                const uint32_t idx = h * kH + f;
                                h_nxt[idx] = to_bf16(bf16_ptr(h_cur + idx) + sub_f * bf16_ptr(inj + h));
                            }
                        }
                        skip_next_hc_rmsnorm = false;
                    }
                    grid_barrier(args.ctrl, next_epoch, tid);
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    pc = 99u;
                    break;
                }
                default:
                    pc = 99u;
                    break;
            }

            if (pc == 99u) break;

            if (pq_count > 0u) {
                const uint32_t gw = cta * 8u + (tid >> 5u);
                const uint32_t lane = tid & 31u;
                if (gw < pq_count) {
                    uint32_t qw = runtime::kNoWeight, qexp = 0u, qkc = 0u;
                    const bf16_t* qin = nullptr;
                    const bf16_t* qup = nullptr;
                    if (pc == 0u) {
                        qw = (gw >= 16u) ? ld.w_ple_val : ld.w_ple_key;
                        qin = args.ple_external;
                        qkc = gw & 15u;
                    } else if (pc == 3u || pc == 11u) {
                        qw = is_final_mixer ? args.w_mixer_down
                            : (pc == 3u ? ld.w_attn_hc_down : ld.w_mlp_hc_down);
                        qin = sc_bf16(kQwen4_35bScratchOffNormed);
                        qkc = gw;
                    } else if (pc == 5u) {
                        const uint32_t slot_id = gw >> 4u;
                        qw = ld.is_gdn
                            ? ((slot_id == 0u) ? ld.w_attn0 : ld.w_attn1)
                            : ((slot_id == 0u) ? ld.w_attn0
                                : ((slot_id == 1u) ? ld.w_attn1
                                    : ((slot_id == 2u) ? ld.w_attn2 : ld.w_attn4)));
                        qin = sc_bf16(kQwen4_35bScratchOffMixed);
                        qkc = gw & 15u;
                    } else if (pc == 14u) {
                        if (gw < 256u) {
                            const uint32_t slot_k = gw >> 5u;
                            const bool is_up = ((gw >> 4u) & 1u) != 0u;
                            qw = is_up ? ld.w_up_experts : ld.w_gate_experts;
                            qexp = static_cast<uint32_t>(args.ctrl->sel_expert[slot_k]);
                            qin = sc_bf16(kQwen4_35bScratchOffMixed);
                            qkc = gw & 15u;
                        } else {
                            qw = ld.w_shared_down_proj;
                            qin = sc_bf16(kQwen4_35bOffMoeSharedGate);
                            qup = sc_bf16(kQwen4_35bOffMoeSharedUp);
                            qkc = gw - 256u;
                        }
                    } else {
                        const uint32_t slot_k = gw >> 2u;
                        qw = ld.w_down_experts;
                        qexp = static_cast<uint32_t>(args.ctrl->sel_expert[slot_k]);
                        qin = sc_bf16(kQwen4_35bOffMoeRoutedGate) + slot_k * kI;
                        qup = sc_bf16(kQwen4_35bOffMoeRoutedUp) + slot_k * kI;
                        qkc = gw & 3u;
                    }
                    const auto& pw = args.weights[qw];
                    if (pw.encoding != kEncBf16) {
                        const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                            static_cast<const uint8_t*>(pw.exl3_suh) +
                            static_cast<uint64_t>(qexp) * pw.exl3_suh_batch_stride_bytes);
                        const bool use_exact_div = !(pc == 15u || (pc == 14u && gw < 256u));
                        quantize_128_chunk_suh(qin, qup, suh, qkc, lane, use_exact_div,
                                               sc_qc() + gw * 32u, sc_qs() + gw);
                    }
                } else if (pc == 14u && pq_count == 256u && cta < 40u) {
                    const bool is_up = (cta >= 36u);
                    const uint32_t nb = (cta - 32u) & 3u;
                    const uint32_t w_sg = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                    const float* yp_base =
                        reinterpret_cast<const float*>(args.scratch + kQwen4_35bScratchOffYprime) +
                        (is_up ? 4096u : 0u) + nb * 128u;
                    if (tid < 128u) {
                        float sum = 0.0f;
                        for (uint32_t sp = 0u; sp < 8u; ++sp) sum += yp_base[sp * 512u + tid];
                        s.u.exl3.accum[tid] = sum;
                    }
                    __syncthreads();
                    const uint16_t* svh = static_cast<const uint16_t*>(args.weights[w_sg].exl3_svh);
                    bf16_t* dst_sg = reinterpret_cast<bf16_t*>(
                        args.scratch +
                        (is_up ? kQwen4_35bOffMoeSharedUp : kQwen4_35bOffMoeSharedGate));
                    rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u, dst_sg + nb * 128u, tid);
                }
                grid_barrier(args.ctrl, next_epoch, tid);
            }

            const bool is_linear = (gemm_mode == kGemmLinear);
            const bool is_linear_pack = (gemm_mode == kGemmLinearPack);
            const bool is_moe_shared_p1 = (gemm_mode == kGemmMoeSharedP1);
            const bool is_moe_p1 = (gemm_mode == kGemmMoeP1);
            const bf16_t* lin_in = (lin_in_off == kExtPleIn) ? args.ple_external : sc_bf16(lin_in_off);
            bf16_t* lin_out = (lin_out_off == kExtFinalOut) ? args.final_hidden_out : sc_bf16(lin_out_off);
            float* yprime_split = reinterpret_cast<float*>(args.scratch + kQwen4_35bScratchOffYprime);

            if (is_linear && is_hc_fast_enc(args.weights[w_idx].encoding)) {
                const auto& lw = args.weights[w_idx];
                const bool is_i8 = (lw.encoding == kEncInt8W32);
                const uint32_t n = lw.rows;
                const uint32_t k = lw.cols;
                const uint32_t warp = tid >> 5u;
                const uint32_t lane = tid & 31u;
                const uint32_t global_warp = cta * 8u + warp;
                if (n == 256u && k == 8192u) {
                    if (cta < 128u) {
                        const uint32_t r = cta * 2u + (warp >> 2u);
                        const uint32_t sp = warp & 3u;
                        const uint32_t c0 = sp * 2048u + lane * 8u;
                        float acc = 0.0f;
                        if (is_i8) {
                            const uint8_t* wcodes = static_cast<const uint8_t*>(lw.codes) +
                                                    static_cast<uint64_t>(r) * 8192u;
                            const __half* wscales = static_cast<const __half*>(lw.scales) +
                                                    static_cast<uint64_t>(r) * 256u;
#pragma clang loop unroll(disable)
                            for (uint32_t seg = 0u; seg < 8u; ++seg) {
                                const uint32_t ca = c0 + seg * 256u;
                                const uint2 wa = *reinterpret_cast<const uint2*>(wcodes + ca);
                                const short8_t xa = *reinterpret_cast<const short8_t*>(lin_in + ca);
                                const float sa = __half2float(wscales[ca >> 5u]);
                                float pa = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    pa += static_cast<float>(static_cast<int8_t>((wa.x >> (j * 8u)) & 0xFFu)) *
                                          bf16_short(xa[j]);
                                    pa += static_cast<float>(static_cast<int8_t>((wa.y >> (j * 8u)) & 0xFFu)) *
                                          bf16_short(xa[j + 4u]);
                                }
                                acc += pa * sa;
                            }
                        } else {
                            const bf16_t* wrow = static_cast<const bf16_t*>(lw.device_ptr) +
                                                 static_cast<uint64_t>(r) * 8192u;
#pragma clang loop unroll(disable)
                            for (uint32_t iter = 0u; iter < 4u; ++iter) {
                                const uint32_t ca = c0 + iter * 512u;
                                const uint32_t cb = ca + 256u;
                                const short8_t wa = *reinterpret_cast<const short8_t*>(wrow + ca);
                                const short8_t xa = *reinterpret_cast<const short8_t*>(lin_in + ca);
                                const short8_t wb = *reinterpret_cast<const short8_t*>(wrow + cb);
                                const short8_t xb = *reinterpret_cast<const short8_t*>(lin_in + cb);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j)
                                    acc += bf16_short(wa[j]) * bf16_short(xa[j]) +
                                           bf16_short(wb[j]) * bf16_short(xb[j]);
                            }
                        }
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                        __syncthreads();
                        if (lane == 0u) s.red[warp] = acc;
                        __syncthreads();
                        if (tid < 2u) {
                            const float raw = __bfloat162float(__float2bfloat16(
                                s.red[tid * 4u + 0u] + s.red[tid * 4u + 1u] +
                                s.red[tid * 4u + 2u] + s.red[tid * 4u + 3u]));
                            const float v = raw * (1.0f / static_cast<float>(kHc));
                            lin_out[cta * 2u + tid] = to_bf16(v / (1.0f + __expf(-v)));
                        }
                    }
                } else if (n == 8192u && k == 256u) {
                    const bf16_t* normed = sc_bf16(kQwen4_35bScratchOffNormed);
                    bf16_t* mixed_out = (pc == 12u && is_final_mixer)
                        ? args.final_hidden_out
                        : sc_bf16(kQwen4_35bScratchOffMixed);
                    const short8_t xv = *reinterpret_cast<const short8_t*>(lin_in + lane * 8u);
                    if (is_i8) {
                        const uint8_t* wcodes_base = static_cast<const uint8_t*>(lw.codes) + lane * 8u;
                        const __half* wscales_base = static_cast<const __half*>(lw.scales) + (lane >> 2u);
#pragma clang loop unroll(disable)
                        for (uint32_t i = global_warp; i < kH; i += kGrid * 8u) {
                            float mix_acc = 0.0f;
#pragma clang loop unroll(disable)
                            for (uint32_t h = 0u; h < kHc; ++h) {
                                const uint32_t r = h * kH + i;
                                const uint2 wi = *reinterpret_cast<const uint2*>(
                                    wcodes_base + static_cast<uint64_t>(r) * 256u);
                                const float s_w = __half2float(
                                    wscales_base[static_cast<uint64_t>(r) * 8u]);
                                float acc = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    acc += static_cast<float>(static_cast<int8_t>((wi.x >> (j * 8u)) & 0xFFu)) *
                                           bf16_short(xv[j]);
                                    acc += static_cast<float>(static_cast<int8_t>((wi.y >> (j * 8u)) & 0xFFu)) *
                                           bf16_short(xv[j + 4u]);
                                }
                                acc *= s_w;
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u)
                                    acc += __shfl_down(acc, off, 32);
                                if (lane == 0u) {
                                    const bf16_t up_bf = to_bf16(acc);
                                    const float g = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                                    mix_acc += g * bf16_ptr(normed + r);
                                }
                            }
                            if (lane == 0u) mixed_out[i] = to_bf16(mix_acc / static_cast<float>(kHc));
                        }
                    } else {
                        const bf16_t* wbf_base = static_cast<const bf16_t*>(lw.device_ptr) + lane * 8u;
                        float xf[8];
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) xf[j] = bf16_short(xv[j]);
                        for (uint32_t i = global_warp; i < kH; i += kGrid * 8u) {
                            float mix_acc = 0.0f;
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h) {
                                const uint32_t r = h * kH + i;
                                const short8_t wv = *reinterpret_cast<const short8_t*>(
                                    wbf_base + static_cast<uint64_t>(r) * 256u);
                                float acc = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) acc += bf16_short(wv[j]) * xf[j];
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u)
                                    acc += __shfl_down(acc, off, 32);
                                if (lane == 0u) {
                                    const bf16_t up_bf = to_bf16(acc);
                                    const float g = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                                    mix_acc += g * bf16_ptr(normed + r);
                                }
                            }
                            if (lane == 0u) mixed_out[i] = to_bf16(mix_acc / static_cast<float>(kHc));
                        }
                    }
                    if (!is_final_mixer && cta == 0u) {
                        const uint32_t w_dn = (pc == 4u) ? ld.w_attn_hc_down : ld.w_mlp_hc_down;
                        if (is_hc_fast_enc(args.weights[w_dn].encoding) &&
                            args.weights[w_dn].rows == 256u && args.weights[w_dn].cols == 8192u) {
                            hc_inject_finish_warp(sc_qs(), sc_bf16(kQwen4_35bScratchOffInject), tid);
                        }
                    }
                    skip_hc_mix = true;
                } else if (!is_i8) {
                    const bf16_t* wmat = static_cast<const bf16_t*>(lw.device_ptr);
                    for (uint32_t r = global_warp; r < n; r += kGrid * 8u) {
                        const bf16_t* wrow = wmat + static_cast<uint64_t>(r) * k;
                        float acc = 0.0f;
                        for (uint32_t c = lane * 8u; c < k; c += 256u) {
                            if (c + 8u <= k) {
                                const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
                                const short8_t xv = *reinterpret_cast<const short8_t*>(lin_in + c);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j)
                                    acc += bf16_short(wv[j]) * bf16_short(xv[j]);
                            } else {
                                for (uint32_t j = 0u; c + j < k; ++j)
                                    acc += bf16_ptr(wrow + c + j) * bf16_ptr(lin_in + c + j);
                            }
                        }
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u)
                            acc += __shfl_down(acc, off, 32);
                        if (lane == 0u) lin_out[r] = to_bf16(acc);
                    }
                }
                grid_barrier(args.ctrl, next_epoch, tid);
                if (skip_hc_mix && pc == 12u && is_final_mixer) {
                    pc = 99u;
                    break;
                }
            } else {
                uint32_t lin_n = 0u, lin_k = 0u, lin_nblocks = 0u, lin_kchunks = 0u, lin_ksplits = 1u;
                uint8_t* sc = args.scratch;
                if (is_linear) {
                    lin_n = args.weights[w_idx].rows;
                    lin_k = args.weights[w_idx].cols;
                    lin_nblocks = lin_n >> 7u;
                    lin_kchunks = lin_k >> 7u;
                    if (lin_nblocks >= 8u && lin_nblocks <= 16u && lin_kchunks >= 8u) {
                        lin_ksplits = kGrid / lin_nblocks;
                        if (lin_ksplits > (lin_kchunks >> 2u)) lin_ksplits = (lin_kchunks >> 2u);
                        const uint32_t max_yprime_splits = static_cast<uint32_t>(
                            (kQwen4_35bScratchOffQCodes - kQwen4_35bScratchOffYprime) /
                            (static_cast<size_t>(lin_n) * sizeof(float)));
                        if (lin_ksplits > max_yprime_splits) lin_ksplits = max_yprime_splits;
                        if (lin_ksplits == 0u) lin_ksplits = 1u;
                    }
                }

                static_assert(kQwen4_35bWidth / 128u <= kGrid,
                              "single-pass linear EXL3 assumes lin_nblocks <= kGrid");
                const bool routed_split2 =
                    is_moe_p1 && (pq_count == 256u) &&
                    args.weights[ld.w_gate_experts].encoding != kEncBf16 &&
                    args.weights[ld.w_up_experts].encoding != kEncBf16 &&
                    args.weights[ld.w_gate_experts].rows == 512u &&
                    args.weights[ld.w_gate_experts].cols == 2048u &&
                    args.weights[ld.w_up_experts].rows == 512u &&
                    args.weights[ld.w_up_experts].cols == 2048u;
                do {
                    if (skip_gemm) break;
                    uint32_t task_w = w_idx;
                    uint32_t task_exp = 0u;
                    uint32_t task_nb = 0u;
                    uint32_t kc0 = 0u, kc1 = 0u;
                    uint32_t q_chunk_base = 0u;
                    const bf16_t* task_in = lin_in;
                    const bf16_t* task_up = nullptr;
                    bf16_t* task_out = lin_out;
                    float* task_partial = s.u.exl3.accum;
                    bool do_rotate = true;

                    if (is_linear) {
                        if (lin_ksplits == 1u) {
                            if (cta >= lin_nblocks) break;
                            task_nb = cta;
                            kc0 = 0u;
                            kc1 = lin_kchunks;
                        } else {
                            if (cta >= lin_nblocks * lin_ksplits) break;
                            task_nb = cta % lin_nblocks;
                            const uint32_t sp = cta / lin_nblocks;
                            kc0 = (sp * lin_kchunks) / lin_ksplits;
                            kc1 = ((sp + 1u) * lin_kchunks) / lin_ksplits;
                            task_partial = yprime_split + sp * lin_n + task_nb * 128u;
                            do_rotate = false;
                        }
                    } else if (is_linear_pack) {
                        if (pc == 0u) {
                            if (cta >= 80u) break;
                            const bool is_v = (cta >= 64u);
                            task_w = is_v ? ld.w_ple_val : ld.w_ple_key;
                            task_nb = is_v ? (cta - 64u) : cta;
                            task_out = sc_bf16(is_v ? kQwen4_35bOffPleVal : kQwen4_35bOffPleKey);
                            q_chunk_base = is_v ? 16u : 0u;
                            kc0 = 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        } else if (ld.is_gdn) {
                            static_assert(kQwen4_35bHidden == 16u * 128u,
                                          "z_split2 assumes in_proj_z K=2048 (16 chunks of 128)");
                            static_assert(kQwen4_35bGdnValFeat == 32u * 128u,
                                          "z_split2 assumes in_proj_z N=4096 (32 blocks of 128)");
                            static_assert(kQwen4_35bScratchOffQCodes - kQwen4_35bScratchOffYprime >=
                                              2u * kQwen4_35bGdnValFeat * sizeof(float),
                                          "z_split2 requires 8192 floats in yprime_split");
                            const bool z_split2 =
                                (args.weights[ld.w_attn1].encoding != kEncBf16) &&
                                (args.weights[ld.w_attn1].rows == kQwen4_35bGdnValFeat) &&
                                (args.weights[ld.w_attn1].cols == kH);
                            if (cta < 64u) {
                                task_w = ld.w_attn0;
                                task_nb = cta;
                                task_out = sc_bf16(kQwen4_35bOffGdnQkv);
                                q_chunk_base = 0u;
                                kc0 = 0u;
                                kc1 = args.weights[task_w].cols >> 7u;
                            } else if (z_split2) {
                                if (cta >= 128u) break;
                                const uint32_t u = cta - 64u;
                                const uint32_t sp = u >> 5u;
                                task_w = ld.w_attn1;
                                task_nb = u & 31u;
                                q_chunk_base = 16u;
                                kc0 = sp * 8u;
                                kc1 = kc0 + 8u;
                                task_partial = yprime_split + u * 128u;
                                do_rotate = false;
                            } else {
                                if (cta >= 96u) break;
                                task_w = ld.w_attn1;
                                task_nb = cta - 64u;
                                task_out = sc_bf16(kQwen4_35bOffGdnZ);
                                q_chunk_base = 16u;
                                kc0 = 0u;
                                kc1 = args.weights[task_w].cols >> 7u;
                            }
                        } else {
                            if (cta >= 77u) break;
                            if (cta < 64u) {
                                task_w = ld.w_attn0;
                                task_nb = cta;
                                task_out = sc_bf16(kQwen4_35bOffQsaQproj);
                                q_chunk_base = 0u;
                            } else if (cta < 68u) {
                                task_w = ld.w_attn1;
                                task_nb = cta - 64u;
                                task_out = sc_bf16(kQwen4_35bOffQsaKRaw);
                                q_chunk_base = 16u;
                            } else if (cta < 72u) {
                                task_w = ld.w_attn2;
                                task_nb = cta - 68u;
                                task_out = sc_bf16(kQwen4_35bOffQsaVRaw);
                                q_chunk_base = 32u;
                            } else {
                                task_w = ld.w_attn4;
                                task_nb = cta - 72u;
                                task_out = sc_bf16(kQwen4_35bOffQsaIdxQk);
                                q_chunk_base = 48u;
                            }
                            kc0 = 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        }
                    } else if (is_moe_shared_p1) {
                        const bool shared_split8 =
                            args.weights[ld.w_shared_gate_proj].encoding != kEncBf16 &&
                            args.weights[ld.w_shared_up_proj].encoding != kEncBf16 &&
                            args.weights[ld.w_shared_gate_proj].rows == 512u &&
                            args.weights[ld.w_shared_gate_proj].cols == 2048u &&
                            args.weights[ld.w_shared_up_proj].rows == 512u &&
                            args.weights[ld.w_shared_up_proj].cols == 2048u;
                        if (shared_split8) {
                            if (cta == 64u) {
                                run_moe_top8_select(args, args.ctrl, s, tid);
                                break;
                            }
                            if (cta >= 64u) break;
                            const bool is_up = (cta >= 32u);
                            const uint32_t u = cta & 31u;
                            const uint32_t sp = u >> 2u;
                            task_w = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                            task_exp = 0u;
                            task_nb = u & 3u;
                            task_in = sc_bf16(kQwen4_35bScratchOffMixed);
                            q_chunk_base = is_up ? 16u : 0u;
                            kc0 = sp * 2u;
                            kc1 = kc0 + 2u;
                            task_partial =
                                yprime_split + (is_up ? 4096u : 0u) + sp * 512u + task_nb * 128u;
                            do_rotate = false;
                        } else {
                            if (cta == 0u) {
                                run_moe_top8_select(args, args.ctrl, s, tid);
                                break;
                            }
                            if (cta > 8u) break;
                            const bool is_up = (cta > 4u);
                            task_w = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                            task_exp = 0u;
                            task_nb = (cta - 1u) & 3u;
                            task_in = sc_bf16(kQwen4_35bScratchOffMixed);
                            task_out = reinterpret_cast<bf16_t*>(
                                sc + (is_up ? kQwen4_35bOffMoeSharedUp : kQwen4_35bOffMoeSharedGate));
                            q_chunk_base = is_up ? 16u : 0u;
                            kc0 = 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        }
                    } else if (is_moe_p1) {
                        if (routed_split2) {
                            if (cta >= 128u) break;
                            const uint32_t slot_k = cta >> 4u;
                            const uint32_t sub = cta & 15u;
                            const bool is_up = (sub >> 3u) != 0u;
                            const uint32_t sp = (sub >> 2u) & 1u;
                            task_w = is_up ? ld.w_up_experts : ld.w_gate_experts;
                            task_exp = static_cast<uint32_t>(args.ctrl->sel_expert[slot_k]);
                            task_nb = sub & 3u;
                            task_in = sc_bf16(kQwen4_35bScratchOffMixed);
                            q_chunk_base = (slot_k * 2u + (is_up ? 1u : 0u)) * 16u;
                            kc0 = sp * 8u;
                            kc1 = kc0 + 8u;
                            task_partial = yprime_split + cta * 128u;
                            do_rotate = false;
                        } else {
                            if (cta >= 80u) break;
                            if (cta < 64u) {
                                const uint32_t slot_k = cta >> 3u;
                                const uint32_t sub = cta & 7u;
                                const bool is_up = (sub >> 2u) != 0u;
                                task_w = is_up ? ld.w_up_experts : ld.w_gate_experts;
                                task_exp = static_cast<uint32_t>(args.ctrl->sel_expert[slot_k]);
                                task_nb = sub & 3u;
                                task_in = sc_bf16(kQwen4_35bScratchOffMixed);
                                task_out = reinterpret_cast<bf16_t*>(
                                    sc + (is_up ? kQwen4_35bOffMoeRoutedUp : kQwen4_35bOffMoeRoutedGate)) + slot_k * kI;
                                q_chunk_base = (slot_k * 2u + (is_up ? 1u : 0u)) * 16u;
                            } else {
                                task_w = ld.w_shared_down_proj;
                                task_exp = 0u;
                                task_nb = cta - 64u;
                                task_in = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffMoeSharedGate);
                                task_up = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffMoeSharedUp);
                                task_out = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffMoeSharedOut);
                                q_chunk_base = 256u;
                            }
                            kc0 = 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        }
                    } else {
                        if (cta >= 128u) break;
                        const uint32_t slot_k = cta >> 4u;
                        task_w = ld.w_down_experts;
                        task_exp = static_cast<uint32_t>(args.ctrl->sel_expert[slot_k]);
                        task_nb = cta & 15u;
                        task_in = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffMoeRoutedGate) + slot_k * kI;
                        task_up = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffMoeRoutedUp) + slot_k * kI;
                        task_out = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffMoeRoutedOut) + slot_k * kH;
                        q_chunk_base = slot_k * 4u;
                        kc0 = 0u;
                        kc1 = args.weights[task_w].cols >> 7u;
                    }

                    const auto& tw = args.weights[task_w];
                    if (tw.encoding == kEncBf16) {
                        const uint32_t tn = tw.rows;
                        const uint32_t tk = tw.cols;
                        const bf16_t* wbase = static_cast<const bf16_t*>(tw.device_ptr) +
                                              static_cast<uint64_t>(task_exp) * tn * tk;
                        const uint32_t warp = tid >> 5u;
                        const uint32_t lane = tid & 31u;
                        for (uint32_t r = task_nb * 128u + warp; r < (task_nb + 1u) * 128u && r < tn; r += 8u) {
                            const bf16_t* wrow = wbase + static_cast<uint64_t>(r) * tk;
                            float acc = 0.0f;
                            for (uint32_t c = lane * 8u; c < tk; c += 256u) {
                                const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    const float gv = bf16_ptr(task_in + c + j);
                                    const float xval = (task_up != nullptr)
                                        ? __bfloat162float(__float2bfloat16(bf16_ptr(task_up + c + j) * (gv / (1.0f + expf(-gv)))))
                                        : gv;
                                    acc += bf16_short(wv[j]) * xval;
                                }
                            }
#pragma unroll
                            for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                            if (lane == 0u) task_out[r] = to_bf16(acc);
                        }
                        __syncthreads();
                    } else {
                        const uint32_t* q_codes_arg = sc_qc() + q_chunk_base * 32u;
                        const float* q_scales_arg = sc_qs() + q_chunk_base;
                        if (is_moe_p1 && cta >= 64u && pq_count == 256u && !routed_split2) {
                            const uint32_t warp = tid >> 5u;
                            const uint32_t lane = tid & 31u;
                            if (warp < 4u) {
                                const uint16_t* suh = static_cast<const uint16_t*>(tw.exl3_suh);
                                quantize_128_chunk_suh(
                                    task_in, task_up, suh, warp, lane, true,
                                    s.u.exl3.shared_q_codes + warp * 32u,
                                    s.u.exl3.shared_q_scales + warp);
                            }
                            __syncthreads();
                            q_codes_arg = s.u.exl3.shared_q_codes;
                            q_scales_arg = s.u.exl3.shared_q_scales;
                        }
                        const uint32_t* tbase = nullptr;
                        uint32_t rate_x2 = 0u, local_nt = 0u;
                        resolve_exl3_expert_block(tw, task_exp, task_nb, tbase, rate_x2, local_nt);
                        const bool nmajor = (tw.experts <= 1u) || tw.cpu_moe_nmajor;
                        gemm_exl3_prequant_f32(
                            nmajor, tbase, rate_x2, local_nt, q_codes_arg,
                            q_scales_arg, tw.rows, tw.cols, kc0, kc1, task_partial, tid);
                        if (do_rotate) {
                            const uint16_t* svh = reinterpret_cast<const uint16_t*>(
                                static_cast<const uint8_t*>(tw.exl3_svh) +
                                static_cast<uint64_t>(task_exp) * tw.exl3_svh_batch_stride_bytes);
                            rotate_out_128_bf16(task_partial, svh + task_nb * 128u,
                                                task_out + task_nb * 128u, tid);
                        }
                    }
                } while (false);

                grid_barrier(args.ctrl, next_epoch, tid);

                if (is_linear && lin_ksplits > 1u) {
                    if (cta < lin_nblocks) {
                        const uint32_t nb = cta;
                        if (tid < 128u) {
                            const float* yp = yprime_split + nb * 128u + tid;
                            float sum = 0.0f;
                            for (uint32_t sp = 0u; sp < lin_ksplits; ++sp) sum += yp[sp * lin_n];
                            s.u.exl3.accum[tid] = sum;
                        }
                        __syncthreads();
                        const uint16_t* svh = static_cast<const uint16_t*>(args.weights[w_idx].exl3_svh);
                        rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u, lin_out + nb * 128u, tid);
                    }
                    grid_barrier(args.ctrl, next_epoch, tid);
                }
            }

            if (pc == 3u || pc == 11u) {
                const uint32_t w_dn_hc = is_final_mixer
                    ? args.w_mixer_down
                    : (pc == 3u ? ld.w_attn_hc_down : ld.w_mlp_hc_down);
                const uint32_t w_up_hc = is_final_mixer
                    ? args.w_mixer_up
                    : (pc == 3u ? ld.w_attn_hc_up : ld.w_mlp_hc_up);
                const bool already_silu =
                    is_hc_fast_enc(args.weights[w_dn_hc].encoding) &&
                    args.weights[w_dn_hc].rows == 256u &&
                    args.weights[w_dn_hc].cols == 8192u;
                const bool up_is_fast = is_hc_fast_enc(args.weights[w_up_hc].encoding);
                if (!(already_silu && up_is_fast)) {
                    hc_inject_finish_and_silu(
                        !is_final_mixer, already_silu, args.weights[w_up_hc],
                        sc_bf16(kQwen4_35bScratchOffHcLow),
                        sc_bf16(kQwen4_35bScratchOffInject),
                        sc_qc(), sc_qs(), args.ctrl, next_epoch, cta, tid);
                }
            }

            if (pc == 0u) pc = 2u;
            else if (pc == 5u) pc = 9u;
            else ++pc;
            }
        }
    }
}

}  // namespace

bool qwen4_35b_megakernel_supported() {
    static std::atomic<int> cached[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev > 0;
    hipDeviceProp_t prop{};
    int blocks_bf16 = 0, blocks_rotg4 = 0;
    const bool ok =
        hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        prop.cooperativeLaunch &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_bf16, qwen4_35b_decode_megakernel_kernel<KVCacheDType::BF16>, kThreads, 0) == hipSuccess &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_rotg4, qwen4_35b_decode_megakernel_kernel<KVCacheDType::ROTG4>, kThreads, 0) == hipSuccess &&
        blocks_bf16 > 0 && blocks_rotg4 > 0 && prop.multiProcessorCount > 0 &&
        static_cast<uint64_t>(blocks_bf16) * static_cast<uint64_t>(prop.multiProcessorCount) >= kGrid &&
        static_cast<uint64_t>(blocks_rotg4) * static_cast<uint64_t>(prop.multiProcessorCount) >= kGrid;
    cached[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

hipError_t launch_qwen4_35b_megakernel(const Qwen4_35bMegakernelArgs& args, hipStream_t stream) {
    if (args.layer_count == 0u || args.layer_count > kQwen4_35bLayers || args.layers == nullptr ||
        args.weights == nullptr || args.params == nullptr || args.token_ids == nullptr ||
        args.final_hidden_out == nullptr || args.ctrl == nullptr || args.scratch == nullptr) {
        return hipErrorInvalidValue;
    }
    void* kernel_args[] = {const_cast<Qwen4_35bMegakernelArgs*>(&args)};
    if (args.kv_dtype == KVCacheDType::ROTG4) {
        return hipLaunchCooperativeKernel(qwen4_35b_decode_megakernel_kernel<KVCacheDType::ROTG4>,
                                          dim3(kGrid, 1u, 1u), dim3(kThreads, 1u, 1u),
                                          kernel_args, 0, stream);
    }
    return hipLaunchCooperativeKernel(qwen4_35b_decode_megakernel_kernel<KVCacheDType::BF16>,
                                      dim3(kGrid, 1u, 1u), dim3(kThreads, 1u, 1u),
                                      kernel_args, 0, stream);
}

}  // namespace shelf::kernel
