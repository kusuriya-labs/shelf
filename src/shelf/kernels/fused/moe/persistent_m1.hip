#include <shelf/kernels/fused/moe/persistent_m1.h>
#include <shelf/kernels/fused/moe/router.h>
#include <shelf/kernels/optimized/linear/config.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/runtime/program/device_program.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>

namespace shelf::kernel {
namespace {

constexpr uint32_t kGrid = 64u;
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kH = 2048u;
constexpr uint32_t kI = 512u;
constexpr uint32_t kE = 256u;
constexpr uint32_t kTopK = 8u;
constexpr uint32_t kRowTile = 16u;
constexpr uint32_t kOutBlock = 128u;
constexpr uint32_t kBits = 4u;
constexpr uint32_t kXqPitch = 272u;
constexpr float kInvSqrt128 = 0.08838834764831844055f;

using f32x8_t = float __attribute__((ext_vector_type(8)));
using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using int32x8_t = int32_t __attribute__((ext_vector_type(8)));
using short8_t = short __attribute__((ext_vector_type(8)));

struct PersistentLds {
    uint64_t base_epoch;
    uint32_t tile;
    float shared_gate;
    int32_t row[kTopK];
    float weight[kTopK];
    float r_val[2];
    int32_t r_idx[2];
    uint32_t r_non_finite[2];
    float r_wave_max[2];
    float r_wave_sum[2];
    int32_t r_win_idx[kTopK];
    float r_win_val[kTopK];
    uint32_t r_sorted[kTopK];
    uint32_t r_group_of[kTopK];
    alignas(16) uint8_t xbuf[16u * kXqPitch];
    alignas(16) float xs[2];
    alignas(16) float accum[kOutBlock];
};

__device__ __forceinline__ float bf16_f32_short(short s) {
    return __uint_as_float(static_cast<uint32_t>(static_cast<uint16_t>(s)) << 16u);
}

__device__ __forceinline__ float bf16_f32_ptr(const shelf::bf16_t* p) {
    return __uint_as_float(static_cast<uint32_t>(p->data) << 16u);
}

__device__ __forceinline__ float fp_barrier(float x) {
    asm("" : "+v"(x));
    return x;
}

__device__ __forceinline__ float warp_dot_bf16_2048(
    const shelf::bf16_t* __restrict__ wrow,
    const shelf::bf16_t* __restrict__ input,
    uint32_t lane) {
    float acc = 0.0f;
    for (uint32_t i = 0u; i < 8u; i += 4u) {
        const uint32_t off = (i << 8u) + (lane << 3u);
        float wf[4][8];
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const short8_t w = *reinterpret_cast<const short8_t*>(wrow + off + (u << 8u));
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) wf[u][j] = bf16_f32_short(w[j]);
        }
        short8_t x[4];
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u)
            x[u] = *reinterpret_cast<const short8_t*>(input + off + (u << 8u));
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j)
                acc += wf[u][j] * bf16_f32_short(x[u][j]);
        }
    }
#pragma unroll
    for (uint32_t s = 16u; s > 0u; s >>= 1u)
        acc += __shfl_down(acc, s, 32);
    return acc;
}

__device__ __forceinline__ void grid_barrier(
    MoePersistentCtrl* ctrl, uint64_t target, uint32_t tid, bool reset_queues) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0u) {
        const uint64_t old = __scoped_atomic_fetch_add(
            &ctrl->arrival, 1ull, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (old == target * kGrid - 1ull) {
            if (reset_queues) {
                __scoped_atomic_store_n(&ctrl->plan_ready, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&ctrl->queue_p1, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&ctrl->queue_p2, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            __scoped_atomic_store_n(&ctrl->flag, target, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(&ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < target) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

__device__ __forceinline__ bool better_pair(float a_val, int32_t a_idx, float b_val, int32_t b_idx) {
    return a_val > b_val || (a_val == b_val && a_idx < b_idx);
}

static_assert(sizeof(MoePersistentB1Args) == 488u);

using ConstArgsPtr = const MoePersistentB1Args __attribute__((address_space(4)))*;

__device__ __forceinline__ ConstArgsPtr phase_args_ptr() {
    auto raw = __builtin_amdgcn_kernarg_segment_ptr();
    ConstArgsPtr p = reinterpret_cast<ConstArgsPtr>(
        (__attribute__((address_space(4))) const char*)raw);
    asm("" : "+s"(p));
    return p;
}

__device__ void run_one_row_router_plan(
    const MoePersistentB1Args __attribute__((address_space(4)))& args, PersistentLds& s, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    float v[4];
    uint32_t idx[4];
    uint32_t non_finite = 0u;
    float best = -INFINITY;
    if (tid < 64u) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t e = tid + i * 64u;
            const float raw = args.ctrl->router_logits[e];
            const bool finite = isfinite(raw);
            if (!finite) ++non_finite;
            const float x = finite ? raw : -INFINITY;
            idx[i] = e;
            v[i] = x;
            if (x > best) best = x;
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u)
            non_finite += __shfl_xor_sync(0xffffffffULL, non_finite, off);
        if (lane == 0u) s.r_non_finite[wave] = non_finite;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u)
            best = fmaxf(best, __shfl_xor_sync(0xffffffffULL, best, off));
        if (lane == 0u) s.r_wave_max[wave] = best;
    }
    __syncthreads();
    if (tid < 64u) {
        const uint32_t row_non_finite = s.r_non_finite[0] + s.r_non_finite[1];
        if (row_non_finite != 0u && tid == 0u && args.error_word != nullptr) {
            atomicCAS(args.error_word,
                      static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                      static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR));
        }
        float row_max = fmaxf(s.r_wave_max[0], s.r_wave_max[1]);
        if (!isfinite(row_max)) row_max = 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            v[i] = expf(v[i] - row_max);
            sum += v[i];
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u)
            sum += __shfl_xor_sync(0xffffffffULL, sum, off);
        if (lane == 0u) s.r_wave_sum[wave] = sum;
    }
    __syncthreads();
    float row_sum = s.r_wave_sum[0] + s.r_wave_sum[1];
    const float inv_sum = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
    if (tid < 64u) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) v[i] *= inv_sum;
    }
    for (uint32_t j = 0u; j < kTopK; ++j) {
        if (tid < 64u) {
            float lv = -1.0f;
            int32_t li = static_cast<int32_t>(kE);
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (v[i] > lv || (v[i] == lv && idx[i] < static_cast<uint32_t>(li))) {
                    lv = v[i];
                    li = static_cast<int32_t>(idx[i]);
                }
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                const float ov = __shfl_xor_sync(0xffffffffULL, lv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffULL, li, off);
                if (better_pair(ov, oi, lv, li)) {
                    lv = ov;
                    li = oi;
                }
            }
            if (lane == 0u) {
                s.r_val[wave] = lv;
                s.r_idx[wave] = li;
            }
        }
        __syncthreads();
        if (tid < 64u) {
            float bv = s.r_val[0];
            int32_t bi = s.r_idx[0];
            if (better_pair(s.r_val[1], s.r_idx[1], bv, bi)) {
                bv = s.r_val[1];
                bi = s.r_idx[1];
            }
            if (tid == 0u) {
                s.r_win_idx[j] = bi;
                s.r_win_val[j] = bv;
            }
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (static_cast<int32_t>(idx[i]) == bi) v[i] = -1.0f;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        float sel_sum = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < kTopK; ++j) sel_sum += s.r_win_val[j];
        uint32_t order[kTopK];
#pragma unroll
        for (uint32_t j = 0u; j < kTopK; ++j) {
            const int32_t e = s.r_win_idx[j];
            args.sel_expert[j] = e;
            args.sel_weight[j] = sel_sum > 0.0f ? s.r_win_val[j] / sel_sum : 0.0f;
            order[j] = static_cast<uint32_t>(e);
        }
        for (uint32_t i = 1u; i < kTopK; ++i) {
            const uint32_t val = order[i];
            uint32_t p = i;
            while (p > 0u && order[p - 1u] > val) {
                order[p] = order[p - 1u];
                --p;
            }
            order[p] = val;
        }
        for (uint32_t g = 0u; g < kTopK; ++g) s.r_sorted[g] = order[g];
        for (uint32_t j = 0u; j < kTopK; ++j) {
            uint32_t g = 0u;
            while (g < kTopK && s.r_sorted[g] != static_cast<uint32_t>(s.r_win_idx[j])) ++g;
            s.r_group_of[j] = g;
        }
        args.expert_row_begin[kE] = kTopK;
        args.expert_group_begin[kE] = kTopK < args.group_capacity ? kTopK : args.group_capacity;
        args.group_count[0] = kTopK;
        args.hit_count[0] = kTopK;
        args.miss_count[0] = 0u;
        for (uint32_t g = 0u; g < kTopK; ++g) {
            args.group_expert[g] = s.r_sorted[g];
            args.group_rows[g] = 1u;
            args.hit_slot[g] = s.r_sorted[g];
            args.hit_rows[g] = 1u;
            args.hit_base[g] = g;
            args.hit_expert_group_begin[s.r_sorted[g]] = g;
        }
        for (uint32_t j = 0u; j < kTopK; ++j)
            args.slot_row_of[j] = static_cast<int32_t>(s.r_group_of[j] * kRowTile);
    }
    __syncthreads();
    for (uint32_t e = tid; e < kE; e += kThreads) {
        uint32_t before = 0u;
        for (uint32_t g = 0u; g < kTopK; ++g)
            if (s.r_sorted[g] < e) ++before;
        args.expert_row_begin[e] = before;
        args.tile_base[e] = before;
        args.expert_group_begin[e] = before < args.group_capacity ? before : args.group_capacity;
        args.tile_counts[e] = 0u;
    }
    for (uint32_t r = tid; r < args.group_capacity * kRowTile; r += kThreads)
        args.row_token[r] = -1;
    __syncthreads();
    if (tid == 0u) {
        for (uint32_t g = 0u; g < kTopK; ++g)
            args.row_token[g * kRowTile] = 0;
    }
}

__device__ __forceinline__ void decode_biased_4(const uint32_t* tile, uint32_t lane,
                                                uint32_t (&biased)[8]) {
    constexpr uint32_t kWords = 8u * kBits;
    constexpr uint32_t kBitsTotal = 256u * kBits;
    const uint32_t base_bit = (lane * 8u * kBits + kBits + kBitsTotal - 16u) % kBitsTotal;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t w0 = tile[i0];
    const uint32_t w1 = tile[i1];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        constexpr uint32_t off_c = (kBits + 32u - 16u) % 32u;
        const uint32_t pos = off_c + i * kBits;
        const uint32_t e = pos + 16u;
        const uint32_t wl = (e - 1u) >> 5u;
        const uint32_t r = 32u - (e - 32u * wl);
        const uint32_t lo = wl == 0u ? w0 : w1;
        const uint32_t hi = wl == 0u ? 0u : w0;
        const uint32_t state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
        biased[i] = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
    }
}

template <bool kExactDiv>
__device__ __forceinline__ uint32_t quantize_chunk_128(
    float v0, float v1, float v2, float v3, uint32_t lane, float& scale_out) {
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
    if constexpr (kExactDiv) {
        auto quant = [&](float v) -> uint32_t {
            const float q = scale > 0.0f ? fminf(fmaxf(rintf(__fdiv_rn(v, scale)), -128.0f), 127.0f) : 0.0f;
            return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
        };
        return quant(v0) | (quant(v1) << 8u) | (quant(v2) << 16u) | (quant(v3) << 24u);
    } else {
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        auto quant = [&](float v) -> uint32_t {
            const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
            return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
        };
        return quant(v0) | (quant(v1) << 8u) | (quant(v2) << 16u) | (quant(v3) << 24u);
    }
}

template <bool kNMajor>
__device__ void gemm_exl3_k2048_n128(
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ suh,
    const uint16_t* __restrict__ svh,
    const shelf::bf16_t* __restrict__ input,
    shelf::bf16_t* __restrict__ out,
    uint32_t n_block,
    uint32_t k_splits,
    PersistentLds& s,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    constexpr uint32_t n_tiles_total = kI / 16u;
    constexpr uint32_t k_tiles_total = kH / 16u;
    const uint32_t n0 = n_block * kOutBlock;
    const uint32_t n_tile = n_block * (kOutBlock / 16u) + warp;
    f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t acc_split0{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t kc = 0u; kc < kH / 128u; kc += 2u) {
        if (warp < 2u) {
            const uint32_t k_base = (kc + warp) * 128u;
            const uint32_t off = k_base + lane * 4u;
            const float s0 = __half2float(__ushort_as_half(suh[off + 0u]));
            const float s1 = __half2float(__ushort_as_half(suh[off + 1u]));
            const float s2 = __half2float(__ushort_as_half(suh[off + 2u]));
            const float s3 = __half2float(__ushort_as_half(suh[off + 3u]));
            const float v0 = kNMajor
                ? fp_barrier(bf16_f32_ptr(input + off + 0u) * s0)
                : bf16_f32_ptr(input + off + 0u) * s0;
            const float v1 = kNMajor
                ? fp_barrier(bf16_f32_ptr(input + off + 1u) * s1)
                : bf16_f32_ptr(input + off + 1u) * s1;
            const float v2 = kNMajor
                ? fp_barrier(bf16_f32_ptr(input + off + 2u) * s2)
                : bf16_f32_ptr(input + off + 2u) * s2;
            const float v3 = kNMajor
                ? fp_barrier(bf16_f32_ptr(input + off + 3u) * s3)
                : bf16_f32_ptr(input + off + 3u) * s3;
            float scale = 0.0f;
            const uint32_t packed = quantize_chunk_128<kNMajor>(v0, v1, v2, v3, lane, scale);
            *reinterpret_cast<uint32_t*>(s.xbuf + warp * 128u + lane * 4u) = packed;
            if (lane == 0u) s.xs[warp] = scale;
        }
        __syncthreads();
        int32x8_t acci{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            uint32_t biased[8];
            const uint32_t kt = kc * 8u + ks;
            const uint64_t tile_idx = kNMajor
                ? static_cast<uint64_t>(n_tile) * k_tiles_total + kt
                : static_cast<uint64_t>(kt) * n_tiles_total + n_tile;
            const uint32_t* tile = trellis + tile_idx * (8u * kBits);
            decode_biased_4(tile, lane, biased);
            const int32x2_t b = *reinterpret_cast<const int32x2_t*>(
                s.xbuf + lane16 * kXqPitch + ks * 16u + lane_high * 8u);
            int32x2_t a;
            a[0] = static_cast<int32_t>((biased[0] | (biased[1] << 8u) |
                                        (biased[2] << 16u) | (biased[3] << 24u)) ^
                                       0x80808080u);
            a[1] = static_cast<int32_t>((biased[4] | (biased[5] << 8u) |
                                        (biased[6] << 16u) | (biased[7] << 24u)) ^
                                       0x80808080u);
            acci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acci, false);
            if ((ks & 7u) == 7u) {
                const float row_scale = s.xs[ks >> 3u];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j)
                    acc[j] += static_cast<float>(acci[j]) * row_scale;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) acci[j] = 0;
            }
        }
        if constexpr (kNMajor) {
            if (k_splits == 2u && kc == 6u) {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc_split0[j] = fp_barrier(acc[j] * shelf::quantization::exl3::kExl3Int8GridStep);
                    acc[j] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    if (lane16 == 0u) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if constexpr (kNMajor) {
                const float v1 = fp_barrier(acc[j] * shelf::quantization::exl3::kExl3Int8GridStep);
                s.accum[warp * 16u + lane_high * 8u + j] = k_splits == 2u ? (acc_split0[j] + v1) : v1;
            } else {
                s.accum[warp * 16u + lane_high * 8u + j] = acc[j];
            }
        }
    }
    __syncthreads();
    if (warp == 0u) {
        float v0 = s.accum[lane * 4u + 0u];
        float v1 = s.accum[lane * 4u + 1u];
        float v2 = s.accum[lane * 4u + 2u];
        float v3 = s.accum[lane * 4u + 3u];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        const float scale = kNMajor
            ? kInvSqrt128
            : (kInvSqrt128 * shelf::quantization::exl3::kExl3Int8GridStep);
        const uint32_t col = n0 + lane * 4u;
        const float y0 = (v0 * scale) * __half2float(__ushort_as_half(svh[col + 0u]));
        const float y1 = (v1 * scale) * __half2float(__ushort_as_half(svh[col + 1u]));
        const float y2 = (v2 * scale) * __half2float(__ushort_as_half(svh[col + 2u]));
        const float y3 = (v3 * scale) * __half2float(__ushort_as_half(svh[col + 3u]));
        shelf::bf16_t* dst = out + col;
        dst[0] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y0))};
        dst[1] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y1))};
        dst[2] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y2))};
        dst[3] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y3))};
    }
    __syncthreads();
}

__device__ __forceinline__ float swiglu_bf16_round(float g, float u) {
    const float a = g / (1.0f + expf(-g));
    return __bfloat162float(__float2bfloat16(u * a));
}

template <bool kNMajor>
__device__ void gemm_exl3_swiglu_k512_n128(
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ suh,
    const uint16_t* __restrict__ svh,
    const shelf::bf16_t* __restrict__ gate_in,
    const shelf::bf16_t* __restrict__ up_in,
    shelf::bf16_t* __restrict__ out,
    uint32_t n_block,
    PersistentLds& s,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    constexpr uint32_t n_tiles_total = kH / 16u;
    constexpr uint32_t k_tiles_total = kI / 16u;
    const uint32_t n0 = n_block * kOutBlock;
    const uint32_t n_tile = n_block * (kOutBlock / 16u) + warp;
    f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t kc = 0u; kc < kI / 128u; kc += 2u) {
        if (warp < 2u) {
            const uint32_t k_base = (kc + warp) * 128u;
            const uint32_t off = k_base + lane * 4u;
            const float s0 = __half2float(__ushort_as_half(suh[off + 0u]));
            const float s1 = __half2float(__ushort_as_half(suh[off + 1u]));
            const float s2 = __half2float(__ushort_as_half(suh[off + 2u]));
            const float s3 = __half2float(__ushort_as_half(suh[off + 3u]));
            const float a0 = swiglu_bf16_round(bf16_f32_ptr(gate_in + off + 0u), bf16_f32_ptr(up_in + off + 0u));
            const float a1 = swiglu_bf16_round(bf16_f32_ptr(gate_in + off + 1u), bf16_f32_ptr(up_in + off + 1u));
            const float a2 = swiglu_bf16_round(bf16_f32_ptr(gate_in + off + 2u), bf16_f32_ptr(up_in + off + 2u));
            const float a3 = swiglu_bf16_round(bf16_f32_ptr(gate_in + off + 3u), bf16_f32_ptr(up_in + off + 3u));
            const float v0 = kNMajor ? fp_barrier(a0 * s0) : a0 * s0;
            const float v1 = kNMajor ? fp_barrier(a1 * s1) : a1 * s1;
            const float v2 = kNMajor ? fp_barrier(a2 * s2) : a2 * s2;
            const float v3 = kNMajor ? fp_barrier(a3 * s3) : a3 * s3;
            float scale = 0.0f;
            const uint32_t packed = quantize_chunk_128<kNMajor>(v0, v1, v2, v3, lane, scale);
            *reinterpret_cast<uint32_t*>(s.xbuf + warp * 128u + lane * 4u) = packed;
            if (lane == 0u) s.xs[warp] = scale;
        }
        __syncthreads();
        int32x8_t acci{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            uint32_t biased[8];
            const uint32_t kt = kc * 8u + ks;
            const uint64_t tile_idx = kNMajor
                ? static_cast<uint64_t>(n_tile) * k_tiles_total + kt
                : static_cast<uint64_t>(kt) * n_tiles_total + n_tile;
            const uint32_t* tile = trellis + tile_idx * (8u * kBits);
            decode_biased_4(tile, lane, biased);
            const int32x2_t b = *reinterpret_cast<const int32x2_t*>(
                s.xbuf + lane16 * kXqPitch + ks * 16u + lane_high * 8u);
            int32x2_t a;
            a[0] = static_cast<int32_t>((biased[0] | (biased[1] << 8u) |
                                        (biased[2] << 16u) | (biased[3] << 24u)) ^
                                       0x80808080u);
            a[1] = static_cast<int32_t>((biased[4] | (biased[5] << 8u) |
                                        (biased[6] << 16u) | (biased[7] << 24u)) ^
                                       0x80808080u);
            acci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acci, false);
            if ((ks & 7u) == 7u) {
                const float row_scale = s.xs[ks >> 3u];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j)
                    acc[j] += static_cast<float>(acci[j]) * row_scale;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) acci[j] = 0;
            }
        }
        __syncthreads();
    }

    if (lane16 == 0u) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if constexpr (kNMajor)
                s.accum[warp * 16u + lane_high * 8u + j] =
                    acc[j] * shelf::quantization::exl3::kExl3Int8GridStep;
            else
                s.accum[warp * 16u + lane_high * 8u + j] = acc[j];
        }
    }
    __syncthreads();
    if (warp == 0u) {
        float v0 = s.accum[lane * 4u + 0u];
        float v1 = s.accum[lane * 4u + 1u];
        float v2 = s.accum[lane * 4u + 2u];
        float v3 = s.accum[lane * 4u + 3u];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        const float scale = kNMajor
            ? kInvSqrt128
            : (kInvSqrt128 * shelf::quantization::exl3::kExl3Int8GridStep);
        const uint32_t col = n0 + lane * 4u;
        const float y0 = (v0 * scale) * __half2float(__ushort_as_half(svh[col + 0u]));
        const float y1 = (v1 * scale) * __half2float(__ushort_as_half(svh[col + 1u]));
        const float y2 = (v2 * scale) * __half2float(__ushort_as_half(svh[col + 2u]));
        const float y3 = (v3 * scale) * __half2float(__ushort_as_half(svh[col + 3u]));
        shelf::bf16_t* dst = out + col;
        dst[0] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y0))};
        dst[1] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y1))};
        dst[2] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y2))};
        dst[3] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y3))};
    }
    __syncthreads();
}

}

__global__ __launch_bounds__(kThreads)
void moe_b1_persistent_kernel(MoePersistentB1Args) {
    const uint32_t cta = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ PersistentLds s;
    {
        const auto* a0 = phase_args_ptr();
        if (tid == 0u) {
            s.base_epoch = __scoped_atomic_load_n(&a0->ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        }
        for (uint32_t i = tid; i < (16u * kXqPitch) / 4u; i += kThreads) {
            reinterpret_cast<uint32_t*>(s.xbuf)[i] = 0u;
        }
        __syncthreads();
        const uint64_t base_epoch = s.base_epoch;

        if (warp < 4u) {
            const uint32_t r = cta * 4u + warp;
            const float val = warp_dot_bf16_2048(
                a0->router_weight + static_cast<size_t>(r) * kH, a0->post_norm, lane);
            if (lane == 0u) a0->ctrl->router_logits[r] = val;
        } else if (cta == 0u && warp == 4u) {
            const float val = warp_dot_bf16_2048(a0->shared_scale_weight, a0->post_norm, lane);
            if (lane == 0u) {
                a0->ctrl->shared_logit = a0->shared_logit_bf16 != 0u
                    ? __bfloat162float(__float2bfloat16(val))
                    : val;
            }
        }

        grid_barrier(a0->ctrl, base_epoch + 1ull, tid, true);

        if (cta == 0u) {
            run_one_row_router_plan(*a0, s, tid);
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (tid == 0u) {
                __scoped_atomic_store_n(&a0->ctrl->plan_ready, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            __syncthreads();
        }
    }

    if (cta != 0u && cta <= 8u) {
        const auto* a1s = phase_args_ptr();
        const uint32_t st = cta - 1u;
        const bool is_up = (st >> 2u) != 0u;
        const uint32_t n_block = st & 3u;
        gemm_exl3_k2048_n128<true>(
            is_up ? a1s->shared_up_trellis : a1s->shared_gate_trellis,
            is_up ? a1s->shared_up_suh : a1s->shared_gate_suh,
            is_up ? a1s->shared_up_svh : a1s->shared_gate_svh,
            a1s->post_norm,
            is_up ? a1s->shared_up_out : a1s->shared_gate_out,
            n_block, a1s->shared_gate_up_splits, s, tid);
        if (tid == 0u) {
            while (__scoped_atomic_load_n(&a1s->ctrl->plan_ready, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) == 0u) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    } else if (cta != 0u) {
        const auto* a1w = phase_args_ptr();
        if (tid == 0u) {
            while (__scoped_atomic_load_n(&a1w->ctrl->plan_ready, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) == 0u) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    }

    {
        const auto* a1r = phase_args_ptr();
        const uint32_t num_experts = a1r->hit_count[0];
        const uint32_t total_p1_tiles = num_experts * 8u;
        for (;;) {
            if (tid == 0u) {
                s.tile = __scoped_atomic_fetch_add(&a1r->ctrl->queue_p1, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            __syncthreads();
            const uint32_t tile = s.tile;
            if (tile >= total_p1_tiles) break;
            const uint32_t g = tile >> 3u;
            const uint32_t sub = tile & 7u;
            const bool is_up = (sub >> 2u) != 0u;
            const uint32_t n_block = sub & 3u;
            const uint32_t expert = a1r->hit_slot[g];
            const uint32_t row_idx = a1r->hit_base[g] * kRowTile;
            const uint8_t* trellis_base = is_up ? a1r->routed_up_trellis : a1r->routed_gate_trellis;
            const uint8_t* suh_base = is_up ? a1r->routed_up_suh : a1r->routed_gate_suh;
            const uint8_t* svh_base = is_up ? a1r->routed_up_svh : a1r->routed_gate_svh;
            const uint64_t t_stride = is_up ? a1r->routed_up_trellis_stride : a1r->routed_gate_trellis_stride;
            const uint64_t suh_stride = is_up ? a1r->routed_up_suh_stride : a1r->routed_gate_suh_stride;
            const uint64_t svh_stride = is_up ? a1r->routed_up_svh_stride : a1r->routed_gate_svh_stride;
            shelf::bf16_t* dst = is_up
                ? a1r->up_rows + static_cast<size_t>(row_idx) * a1r->up_row_stride
                : a1r->gate_rows + static_cast<size_t>(row_idx) * a1r->gate_row_stride;
            gemm_exl3_k2048_n128<false>(
                reinterpret_cast<const uint32_t*>(trellis_base + static_cast<uint64_t>(expert) * t_stride),
                reinterpret_cast<const uint16_t*>(suh_base + static_cast<uint64_t>(expert) * suh_stride),
                reinterpret_cast<const uint16_t*>(svh_base + static_cast<uint64_t>(expert) * svh_stride),
                a1r->post_norm, dst, n_block, 1u, s, tid);
        }

        grid_barrier(a1r->ctrl, s.base_epoch + 2ull, tid, false);
    }

    {
        const auto* a2 = phase_args_ptr();
        const uint32_t num_experts = a2->hit_count[0];
        const uint32_t total_p2_tiles = (num_experts + 1u) * 16u;
        for (;;) {
            if (tid == 0u) {
                s.tile = __scoped_atomic_fetch_add(&a2->ctrl->queue_p2, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            __syncthreads();
            const uint32_t tile = s.tile;
            if (tile >= total_p2_tiles) break;
            if (tile < 16u) {
                gemm_exl3_swiglu_k512_n128<true>(
                    a2->shared_down_trellis, a2->shared_down_suh, a2->shared_down_svh,
                    a2->shared_gate_out, a2->shared_up_out, a2->shared_out,
                    tile, s, tid);
            } else {
                const uint32_t u = tile - 16u;
                const uint32_t g = u >> 4u;
                const uint32_t n_block = u & 15u;
                const uint32_t expert = a2->hit_slot[g];
                const uint32_t row_idx = a2->hit_base[g] * kRowTile;
                gemm_exl3_swiglu_k512_n128<false>(
                    reinterpret_cast<const uint32_t*>(a2->routed_down_trellis + static_cast<uint64_t>(expert) * a2->routed_down_trellis_stride),
                    reinterpret_cast<const uint16_t*>(a2->routed_down_suh + static_cast<uint64_t>(expert) * a2->routed_down_suh_stride),
                    reinterpret_cast<const uint16_t*>(a2->routed_down_svh + static_cast<uint64_t>(expert) * a2->routed_down_svh_stride),
                    a2->gate_rows + static_cast<size_t>(row_idx) * a2->gate_row_stride,
                    a2->up_rows + static_cast<size_t>(row_idx) * a2->up_row_stride,
                    a2->expert_out + static_cast<size_t>(row_idx) * a2->expert_out_stride,
                    n_block, s, tid);
            }
        }

        grid_barrier(a2->ctrl, s.base_epoch + 3ull, tid, false);
    }

    {
        const auto* a3 = phase_args_ptr();
        if (tid < kTopK) {
            s.row[tid] = a3->slot_row_of[tid];
            s.weight[tid] = a3->sel_weight[tid];
        }
        __syncthreads();
        if (tid == 0u) {
            for (uint32_t i = 1u; i < kTopK; ++i) {
                const int32_t key_row = s.row[i];
                const float key_weight = s.weight[i];
                int32_t j = static_cast<int32_t>(i) - 1;
                while (j >= 0 && s.row[j] > key_row) {
                    s.row[j + 1] = s.row[j];
                    s.weight[j + 1] = s.weight[j];
                    --j;
                }
                s.row[j + 1] = key_row;
                s.weight[j + 1] = key_weight;
            }
            const float g_logit = a3->ctrl->shared_logit;
            s.shared_gate = 1.0f / (1.0f + __expf(-g_logit));
        }
        __syncthreads();
        if (tid < 32u) {
            const uint32_t f = cta * 32u + tid;
            float acc = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < kTopK; ++j) {
                const int32_t row = s.row[j];
                if (row < 0) continue;
                const float val = bf16_f32_ptr(
                    a3->expert_out + static_cast<size_t>(row) * a3->expert_out_stride + f);
                acc = __fmaf_rn(s.weight[j], val, acc);
            }
            const float shared_val = bf16_f32_ptr(a3->shared_out + f);
            acc = __fmaf_rn(s.shared_gate, shared_val, acc);
            const float ffn_bf16 = __bfloat162float(__float2bfloat16(acc));
            const float res = bf16_f32_ptr(a3->attention_residual + f);
            a3->layer_output[f] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(ffn_bf16 + res))};
        }
    }
}

bool moe_b1_persistent_m1_supported() {
    static std::atomic<int> cached[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev > 0;
    hipDeviceProp_t prop{};
    int blocks_per_mp = 0;
    const bool ok =
        hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.cooperativeLaunch &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_mp, moe_b1_persistent_kernel, kThreads, 0) == hipSuccess &&
        blocks_per_mp > 0 && prop.multiProcessorCount > 0 &&
        static_cast<uint64_t>(blocks_per_mp) * static_cast<uint64_t>(prop.multiProcessorCount) >= kGrid;
    cached[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

hipError_t launch_moe_b1_persistent_m1(const MoePersistentB1Args& args, hipStream_t stream) {
    if (args.post_norm == nullptr || args.attention_residual == nullptr ||
        args.layer_output == nullptr || args.router_weight == nullptr ||
        args.shared_scale_weight == nullptr ||
        args.routed_gate_trellis == nullptr || args.routed_gate_suh == nullptr ||
        args.routed_gate_svh == nullptr || args.routed_up_trellis == nullptr ||
        args.routed_up_suh == nullptr || args.routed_up_svh == nullptr ||
        args.routed_down_trellis == nullptr || args.routed_down_suh == nullptr ||
        args.routed_down_svh == nullptr || args.shared_gate_trellis == nullptr ||
        args.shared_gate_suh == nullptr || args.shared_gate_svh == nullptr ||
        args.shared_up_trellis == nullptr || args.shared_up_suh == nullptr ||
        args.shared_up_svh == nullptr || args.shared_down_trellis == nullptr ||
        args.shared_down_suh == nullptr || args.shared_down_svh == nullptr ||
        args.gate_rows == nullptr || args.up_rows == nullptr || args.expert_out == nullptr ||
        args.shared_gate_out == nullptr || args.shared_up_out == nullptr ||
        args.shared_out == nullptr || args.sel_expert == nullptr || args.sel_weight == nullptr ||
        args.tile_counts == nullptr || args.expert_row_begin == nullptr ||
        args.tile_base == nullptr || args.expert_group_begin == nullptr ||
        args.group_expert == nullptr || args.group_rows == nullptr || args.group_count == nullptr ||
        args.row_token == nullptr || args.slot_row_of == nullptr || args.hit_slot == nullptr ||
        args.hit_rows == nullptr || args.hit_base == nullptr || args.hit_count == nullptr ||
        args.hit_expert_group_begin == nullptr || args.miss_count == nullptr ||
        args.ctrl == nullptr)
        return hipErrorInvalidValue;
    if (args.group_capacity < kTopK || args.gate_row_stride < kI ||
        args.up_row_stride < kI || args.expert_out_stride < kH ||
        args.shared_gate_up_splits == 0u || args.shared_gate_up_splits > 2u)
        return hipErrorInvalidValue;
    if (!moe_b1_persistent_m1_supported()) return hipErrorNotSupported;
    void* params[] = {const_cast<MoePersistentB1Args*>(&args)};
    return hipLaunchCooperativeKernel(reinterpret_cast<const void*>(moe_b1_persistent_kernel),
                                      dim3(kGrid), dim3(kThreads), params, 0, stream);
}

hipError_t try_launch_moe_b1_persistent_m1(const MoePersistentB1Args& args, hipStream_t stream,
                                           bool& launched) {
    launched = false;
    if (!moe_b1_persistent_m1_supported()) return hipSuccess;
    const auto err = launch_moe_b1_persistent_m1(args, stream);
    if (err == hipErrorCooperativeLaunchTooLarge || err == hipErrorNotSupported ||
        err == hipErrorLaunchOutOfResources || err == hipErrorInvalidConfiguration) {
        (void)hipGetLastError();
        return hipSuccess;
    }
    launched = err == hipSuccess;
    return err;
}

namespace {

constexpr uint32_t kEp4H = 2560u;
constexpr uint32_t kEp4I = 640u;
constexpr uint32_t kEp4EGlobal = 512u;
constexpr uint32_t kEp4ELocal = 128u;
constexpr uint32_t kEp4TopK = 10u;

struct PersistentEp4Lds {
    uint64_t base_epoch;
    uint32_t tile;
    uint32_t owned_count;
    float shared_gate;
    float r_val[2];
    int32_t r_idx[2];
    uint32_t r_non_finite[2];
    float r_wave_max[2];
    float r_wave_sum[2];
    int32_t r_win_idx[kEp4TopK];
    float r_win_val[kEp4TopK];
    uint32_t r_owned_e[kEp4TopK];
    float r_owned_w[kEp4TopK];
    alignas(16) uint8_t xbuf[16u * kXqPitch];
    alignas(16) float xs[2];
    alignas(16) float accum[kOutBlock];
};

using ConstEp4ArgsPtr = const MoePersistentEp4B1Args __attribute__((address_space(4)))*;

__device__ __forceinline__ ConstEp4ArgsPtr phase_ep4_args_ptr() {
    auto raw = __builtin_amdgcn_kernarg_segment_ptr();
    ConstEp4ArgsPtr p = reinterpret_cast<ConstEp4ArgsPtr>(
        (__attribute__((address_space(4))) const char*)raw);
    asm("" : "+s"(p));
    return p;
}

__device__ __forceinline__ float warp_dot_bf16_2560(
    const shelf::bf16_t* __restrict__ wrow,
    const shelf::bf16_t* __restrict__ input,
    uint32_t lane) {
    float acc = 0.0f;
    for (uint32_t i = 0u; i < 10u; i += 2u) {
        const uint32_t off = (i << 8u) + (lane << 3u);
        const short8_t w0 = *reinterpret_cast<const short8_t*>(wrow + off);
        const short8_t w1 = *reinterpret_cast<const short8_t*>(wrow + off + 256u);
        const short8_t x0 = *reinterpret_cast<const short8_t*>(input + off);
        const short8_t x1 = *reinterpret_cast<const short8_t*>(input + off + 256u);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc += bf16_f32_short(w0[j]) * bf16_f32_short(x0[j]);
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc += bf16_f32_short(w1[j]) * bf16_f32_short(x1[j]);
        }
    }
#pragma unroll
    for (uint32_t s = 16u; s > 0u; s >>= 1u) {
        acc += __shfl_down(acc, s, 32);
    }
    return acc;
}

__device__ void run_one_row_router_plan_ep4(
    const MoePersistentEp4B1Args __attribute__((address_space(4)))& args,
    PersistentEp4Lds& s, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    float v[8];
    uint32_t idx[8];
    uint32_t non_finite = 0u;
    float best = -INFINITY;
    if (tid < 64u) {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t e = tid + i * 64u;
            const float raw = args.workspace->router_logits[e];
            const bool finite = isfinite(raw);
            if (!finite) ++non_finite;
            const float x = finite ? raw : -INFINITY;
            idx[i] = e;
            v[i] = x;
            if (x > best) best = x;
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u)
            non_finite += __shfl_xor_sync(0xffffffffULL, non_finite, off);
        if (lane == 0u) s.r_non_finite[wave] = non_finite;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u)
            best = fmaxf(best, __shfl_xor_sync(0xffffffffULL, best, off));
        if (lane == 0u) s.r_wave_max[wave] = best;
    }
    __syncthreads();
    if (tid < 64u) {
        const uint32_t row_non_finite = s.r_non_finite[0] + s.r_non_finite[1];
        if (row_non_finite != 0u && tid == 0u && args.error_word != nullptr) {
            atomicCAS(args.error_word,
                      static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                      static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR));
        }
        float row_max = fmaxf(s.r_wave_max[0], s.r_wave_max[1]);
        if (!isfinite(row_max)) row_max = 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            v[i] = expf(v[i] - row_max);
            sum += v[i];
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u)
            sum += __shfl_xor_sync(0xffffffffULL, sum, off);
        if (lane == 0u) s.r_wave_sum[wave] = sum;
    }
    __syncthreads();
    const float row_sum = s.r_wave_sum[0] + s.r_wave_sum[1];
    const float inv_sum = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
    if (tid < 64u) {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) v[i] *= inv_sum;
    }
    for (uint32_t j = 0u; j < kEp4TopK; ++j) {
        if (tid < 64u) {
            float lv = -1.0f;
            int32_t li = static_cast<int32_t>(kEp4EGlobal);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (v[i] > lv || (v[i] == lv && idx[i] < static_cast<uint32_t>(li))) {
                    lv = v[i];
                    li = static_cast<int32_t>(idx[i]);
                }
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                const float ov = __shfl_xor_sync(0xffffffffULL, lv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffULL, li, off);
                if (better_pair(ov, oi, lv, li)) {
                    lv = ov;
                    li = oi;
                }
            }
            if (lane == 0u) {
                s.r_val[wave] = lv;
                s.r_idx[wave] = li;
            }
        }
        __syncthreads();
        if (tid < 64u) {
            float bv = s.r_val[0];
            int32_t bi = s.r_idx[0];
            if (better_pair(s.r_val[1], s.r_idx[1], bv, bi)) {
                bv = s.r_val[1];
                bi = s.r_idx[1];
            }
            if (tid == 0u) {
                s.r_win_idx[j] = bi;
                s.r_win_val[j] = bv;
            }
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (static_cast<int32_t>(idx[i]) == bi) v[i] = -1.0f;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        float sel_sum = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < kEp4TopK; ++j) sel_sum += s.r_win_val[j];
        uint32_t cnt = 0u;
        for (uint32_t j = 0u; j < kEp4TopK; ++j) {
            const uint32_t ge = static_cast<uint32_t>(s.r_win_idx[j]);
            if (ge >= args.expert_begin && ge < args.expert_begin + kEp4ELocal) {
                s.r_owned_e[cnt] = ge - args.expert_begin;
                s.r_owned_w[cnt] = sel_sum > 0.0f ? s.r_win_val[j] / sel_sum : 0.0f;
                ++cnt;
            }
        }
        for (uint32_t i = 1u; i < cnt; ++i) {
            const uint32_t ke = s.r_owned_e[i];
            const float kw = s.r_owned_w[i];
            uint32_t p = i;
            while (p > 0u && s.r_owned_e[p - 1u] > ke) {
                s.r_owned_e[p] = s.r_owned_e[p - 1u];
                s.r_owned_w[p] = s.r_owned_w[p - 1u];
                --p;
            }
            s.r_owned_e[p] = ke;
            s.r_owned_w[p] = kw;
        }
        args.workspace->ep4_owned_count = cnt;
        for (uint32_t g = 0u; g < cnt; ++g) {
            args.workspace->ep4_owned_expert[g] = s.r_owned_e[g];
            args.workspace->ep4_owned_weight[g] = s.r_owned_w[g];
        }
    }
}

__device__ __forceinline__ float swiglu_ep4_eval(float g, float u, uint32_t bf16_intermediate) {
    float a = g / (1.0f + expf(-g));
    if (bf16_intermediate != 0u) {
        a = __bfloat162float(__float2bfloat16(a));
    }
    return __bfloat162float(__float2bfloat16(u * a));
}

template <bool kNMajor>
__device__ void gemm_exl3_k2560_n128(
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ suh,
    const uint16_t* __restrict__ svh,
    const shelf::bf16_t* __restrict__ input,
    shelf::bf16_t* __restrict__ out,
    uint32_t n_block,
    uint32_t k_splits,
    PersistentEp4Lds& s,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    constexpr uint32_t n_tiles_total = kEp4I / 16u;
    constexpr uint32_t k_tiles_total = kEp4H / 16u;
    const uint32_t n0 = n_block * kOutBlock;
    const uint32_t n_tile = n_block * (kOutBlock / 16u) + warp;
    f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t acc_split0{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t kc = 0u; kc < kEp4H / 128u; kc += 2u) {
        if (warp < 2u) {
            const uint32_t k_base = (kc + warp) * 128u;
            const uint32_t off = k_base + lane * 4u;
            const float s0 = __half2float(__ushort_as_half(suh[off + 0u]));
            const float s1 = __half2float(__ushort_as_half(suh[off + 1u]));
            const float s2 = __half2float(__ushort_as_half(suh[off + 2u]));
            const float s3 = __half2float(__ushort_as_half(suh[off + 3u]));
            const float v0 = kNMajor
                ? fp_barrier(bf16_f32_ptr(input + off + 0u) * s0)
                : bf16_f32_ptr(input + off + 0u) * s0;
            const float v1 = kNMajor
                ? fp_barrier(bf16_f32_ptr(input + off + 1u) * s1)
                : bf16_f32_ptr(input + off + 1u) * s1;
            const float v2 = kNMajor
                ? fp_barrier(bf16_f32_ptr(input + off + 2u) * s2)
                : bf16_f32_ptr(input + off + 2u) * s2;
            const float v3 = kNMajor
                ? fp_barrier(bf16_f32_ptr(input + off + 3u) * s3)
                : bf16_f32_ptr(input + off + 3u) * s3;
            float scale = 0.0f;
            const uint32_t packed = quantize_chunk_128<kNMajor>(v0, v1, v2, v3, lane, scale);
            *reinterpret_cast<uint32_t*>(s.xbuf + warp * 128u + lane * 4u) = packed;
            if (lane == 0u) s.xs[warp] = scale;
        }
        __syncthreads();
        int32x8_t acci{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            uint32_t biased[8];
            const uint32_t kt = kc * 8u + ks;
            const uint64_t tile_idx = kNMajor
                ? static_cast<uint64_t>(n_tile) * k_tiles_total + kt
                : static_cast<uint64_t>(kt) * n_tiles_total + n_tile;
            const uint32_t* tile = trellis + tile_idx * (8u * kBits);
            decode_biased_4(tile, lane, biased);
            const int32x2_t b = *reinterpret_cast<const int32x2_t*>(
                s.xbuf + lane16 * kXqPitch + ks * 16u + lane_high * 8u);
            int32x2_t a;
            a[0] = static_cast<int32_t>((biased[0] | (biased[1] << 8u) |
                                        (biased[2] << 16u) | (biased[3] << 24u)) ^
                                       0x80808080u);
            a[1] = static_cast<int32_t>((biased[4] | (biased[5] << 8u) |
                                        (biased[6] << 16u) | (biased[7] << 24u)) ^
                                       0x80808080u);
            acci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acci, false);
            if ((ks & 7u) == 7u) {
                const float row_scale = s.xs[ks >> 3u];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j)
                    acc[j] += static_cast<float>(acci[j]) * row_scale;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) acci[j] = 0;
            }
        }
        if constexpr (kNMajor) {
            if (k_splits == 2u && kc == 8u) {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc_split0[j] = fp_barrier(acc[j] * shelf::quantization::exl3::kExl3Int8GridStep);
                    acc[j] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    if (lane16 == 0u) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if constexpr (kNMajor) {
                const float v1 = fp_barrier(acc[j] * shelf::quantization::exl3::kExl3Int8GridStep);
                s.accum[warp * 16u + lane_high * 8u + j] = k_splits == 2u ? (acc_split0[j] + v1) : v1;
            } else {
                s.accum[warp * 16u + lane_high * 8u + j] = acc[j];
            }
        }
    }
    __syncthreads();
    if (warp == 0u) {
        float v0 = s.accum[lane * 4u + 0u];
        float v1 = s.accum[lane * 4u + 1u];
        float v2 = s.accum[lane * 4u + 2u];
        float v3 = s.accum[lane * 4u + 3u];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        const float scale = kNMajor
            ? kInvSqrt128
            : (kInvSqrt128 * shelf::quantization::exl3::kExl3Int8GridStep);
        const uint32_t col = n0 + lane * 4u;
        const float y0 = (v0 * scale) * __half2float(__ushort_as_half(svh[col + 0u]));
        const float y1 = (v1 * scale) * __half2float(__ushort_as_half(svh[col + 1u]));
        const float y2 = (v2 * scale) * __half2float(__ushort_as_half(svh[col + 2u]));
        const float y3 = (v3 * scale) * __half2float(__ushort_as_half(svh[col + 3u]));
        shelf::bf16_t* dst = out + col;
        dst[0] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y0))};
        dst[1] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y1))};
        dst[2] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y2))};
        dst[3] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y3))};
    }
    __syncthreads();
}

template <bool kNMajor>
__device__ void gemm_exl3_swiglu_k640_n128(
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ suh,
    const uint16_t* __restrict__ svh,
    const shelf::bf16_t* __restrict__ gate_in,
    const shelf::bf16_t* __restrict__ up_in,
    shelf::bf16_t* __restrict__ out,
    uint32_t n_block,
    uint32_t bf16_intermediate,
    PersistentEp4Lds& s,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    constexpr uint32_t n_tiles_total = kEp4H / 16u;
    constexpr uint32_t k_tiles_total = kEp4I / 16u;
    const uint32_t n0 = n_block * kOutBlock;
    const uint32_t n_tile = n_block * (kOutBlock / 16u) + warp;
    f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t kc = 0u; kc < kEp4I / 128u; kc += 2u) {
        const uint32_t pair_chunks = (kc + 1u < kEp4I / 128u) ? 2u : 1u;
        if (warp < pair_chunks) {
            const uint32_t k_base = (kc + warp) * 128u;
            const uint32_t off = k_base + lane * 4u;
            const float s0 = __half2float(__ushort_as_half(suh[off + 0u]));
            const float s1 = __half2float(__ushort_as_half(suh[off + 1u]));
            const float s2 = __half2float(__ushort_as_half(suh[off + 2u]));
            const float s3 = __half2float(__ushort_as_half(suh[off + 3u]));
            const float a0 = swiglu_ep4_eval(bf16_f32_ptr(gate_in + off + 0u), bf16_f32_ptr(up_in + off + 0u), bf16_intermediate);
            const float a1 = swiglu_ep4_eval(bf16_f32_ptr(gate_in + off + 1u), bf16_f32_ptr(up_in + off + 1u), bf16_intermediate);
            const float a2 = swiglu_ep4_eval(bf16_f32_ptr(gate_in + off + 2u), bf16_f32_ptr(up_in + off + 2u), bf16_intermediate);
            const float a3 = swiglu_ep4_eval(bf16_f32_ptr(gate_in + off + 3u), bf16_f32_ptr(up_in + off + 3u), bf16_intermediate);
            const float v0 = kNMajor ? fp_barrier(a0 * s0) : a0 * s0;
            const float v1 = kNMajor ? fp_barrier(a1 * s1) : a1 * s1;
            const float v2 = kNMajor ? fp_barrier(a2 * s2) : a2 * s2;
            const float v3 = kNMajor ? fp_barrier(a3 * s3) : a3 * s3;
            float scale = 0.0f;
            const uint32_t packed = quantize_chunk_128<kNMajor>(v0, v1, v2, v3, lane, scale);
            *reinterpret_cast<uint32_t*>(s.xbuf + warp * 128u + lane * 4u) = packed;
            if (lane == 0u) s.xs[warp] = scale;
        }
        __syncthreads();
        const uint32_t ks_end = pair_chunks * 8u;
        int32x8_t acci{0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t ks = 0u; ks < ks_end; ++ks) {
            uint32_t biased[8];
            const uint32_t kt = kc * 8u + ks;
            const uint64_t tile_idx = kNMajor
                ? static_cast<uint64_t>(n_tile) * k_tiles_total + kt
                : static_cast<uint64_t>(kt) * n_tiles_total + n_tile;
            const uint32_t* tile = trellis + tile_idx * (8u * kBits);
            decode_biased_4(tile, lane, biased);
            const int32x2_t b = *reinterpret_cast<const int32x2_t*>(
                s.xbuf + lane16 * kXqPitch + ks * 16u + lane_high * 8u);
            int32x2_t a;
            a[0] = static_cast<int32_t>((biased[0] | (biased[1] << 8u) |
                                        (biased[2] << 16u) | (biased[3] << 24u)) ^
                                       0x80808080u);
            a[1] = static_cast<int32_t>((biased[4] | (biased[5] << 8u) |
                                        (biased[6] << 16u) | (biased[7] << 24u)) ^
                                       0x80808080u);
            acci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acci, false);
            if ((ks & 7u) == 7u) {
                const float row_scale = s.xs[ks >> 3u];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j)
                    acc[j] += static_cast<float>(acci[j]) * row_scale;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) acci[j] = 0;
            }
        }
        __syncthreads();
    }

    if (lane16 == 0u) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if constexpr (kNMajor)
                s.accum[warp * 16u + lane_high * 8u + j] =
                    acc[j] * shelf::quantization::exl3::kExl3Int8GridStep;
            else
                s.accum[warp * 16u + lane_high * 8u + j] = acc[j];
        }
    }
    __syncthreads();
    if (warp == 0u) {
        float v0 = s.accum[lane * 4u + 0u];
        float v1 = s.accum[lane * 4u + 1u];
        float v2 = s.accum[lane * 4u + 2u];
        float v3 = s.accum[lane * 4u + 3u];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        const float scale = kNMajor
            ? kInvSqrt128
            : (kInvSqrt128 * shelf::quantization::exl3::kExl3Int8GridStep);
        const uint32_t col = n0 + lane * 4u;
        const float y0 = (v0 * scale) * __half2float(__ushort_as_half(svh[col + 0u]));
        const float y1 = (v1 * scale) * __half2float(__ushort_as_half(svh[col + 1u]));
        const float y2 = (v2 * scale) * __half2float(__ushort_as_half(svh[col + 2u]));
        const float y3 = (v3 * scale) * __half2float(__ushort_as_half(svh[col + 3u]));
        shelf::bf16_t* dst = out + col;
        dst[0] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y0))};
        dst[1] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y1))};
        dst[2] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y2))};
        dst[3] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y3))};
    }
    __syncthreads();
}

}

__global__ __launch_bounds__(kThreads)
void moe_b1_persistent_ep4_kernel(MoePersistentEp4B1Args) {
    const uint32_t cta = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ PersistentEp4Lds s;
    {
        const auto* a0 = phase_ep4_args_ptr();
        if (tid == 0u) {
            s.base_epoch = __scoped_atomic_load_n(&a0->ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        }
        for (uint32_t i = tid; i < (16u * kXqPitch) / 4u; i += kThreads) {
            reinterpret_cast<uint32_t*>(s.xbuf)[i] = 0u;
        }
        __syncthreads();
        const uint64_t base_epoch = s.base_epoch;

        const uint32_t r = cta * 8u + warp;
        const float val = warp_dot_bf16_2560(
            a0->router_weight + static_cast<size_t>(r) * kEp4H, a0->post_norm, lane);
        if (lane == 0u) a0->workspace->router_logits[r] = val;

        if (a0->has_shared != 0u && cta == 0u && warp == 0u) {
            const float sval = warp_dot_bf16_2560(a0->shared_scale_weight, a0->post_norm, lane);
            if (lane == 0u) {
                a0->ctrl->shared_logit = a0->shared_logit_bf16 != 0u
                    ? __bfloat162float(__float2bfloat16(sval))
                    : sval;
            }
        }

        grid_barrier(a0->ctrl, base_epoch + 1ull, tid, true);

        if (cta == 0u) {
            run_one_row_router_plan_ep4(*a0, s, tid);
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (tid == 0u) {
                __scoped_atomic_store_n(&a0->ctrl->plan_ready, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            __syncthreads();
        }
    }

    {
        const auto* a1s = phase_ep4_args_ptr();
        if (a1s->has_shared != 0u && cta >= 1u && cta <= 10u) {
            const uint32_t st = cta - 1u;
            const bool is_up = st >= 5u;
            const uint32_t n_block = is_up ? (st - 5u) : st;
            const uint32_t* trellis = is_up ? a1s->shared_up_trellis : a1s->shared_gate_trellis;
            const uint16_t* suh = is_up ? a1s->shared_up_suh : a1s->shared_gate_suh;
            const uint16_t* svh = is_up ? a1s->shared_up_svh : a1s->shared_gate_svh;
            shelf::bf16_t* dst = is_up ? a1s->workspace->ep4_shared_up : a1s->workspace->ep4_shared_gate;
            if (a1s->shared_nmajor != 0u) {
                gemm_exl3_k2560_n128<true>(trellis, suh, svh, a1s->post_norm, dst,
                                           n_block, a1s->shared_gate_up_splits, s, tid);
            } else {
                gemm_exl3_k2560_n128<false>(trellis, suh, svh, a1s->post_norm, dst,
                                            n_block, 1u, s, tid);
            }
        }
        if (cta != 0u) {
            if (tid == 0u) {
                while (__scoped_atomic_load_n(&a1s->ctrl->plan_ready, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) == 0u) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __syncthreads();
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        }
    }

    {
        const auto* a1r = phase_ep4_args_ptr();
        const uint32_t num_experts = a1r->workspace->ep4_owned_count;
        const uint32_t total_p1_tiles = num_experts * 10u;
        for (;;) {
            if (tid == 0u) {
                s.tile = __scoped_atomic_fetch_add(&a1r->ctrl->queue_p1, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            __syncthreads();
            const uint32_t tile = s.tile;
            if (tile >= total_p1_tiles) break;
            const uint32_t g = tile / 10u;
            const uint32_t sub = tile - g * 10u;
            const bool is_up = sub >= 5u;
            const uint32_t n_block = is_up ? (sub - 5u) : sub;
            const uint32_t expert = a1r->workspace->ep4_owned_expert[g];
            const uint8_t* trellis_base = is_up ? a1r->routed_up_trellis : a1r->routed_gate_trellis;
            const uint8_t* suh_base = is_up ? a1r->routed_up_suh : a1r->routed_gate_suh;
            const uint8_t* svh_base = is_up ? a1r->routed_up_svh : a1r->routed_gate_svh;
            const uint64_t t_stride = is_up ? a1r->routed_up_trellis_stride : a1r->routed_gate_trellis_stride;
            const uint64_t suh_stride = is_up ? a1r->routed_up_suh_stride : a1r->routed_gate_suh_stride;
            const uint64_t svh_stride = is_up ? a1r->routed_up_svh_stride : a1r->routed_gate_svh_stride;
            shelf::bf16_t* dst = is_up ? a1r->workspace->ep4_routed_up[g] : a1r->workspace->ep4_routed_gate[g];
            gemm_exl3_k2560_n128<false>(
                reinterpret_cast<const uint32_t*>(trellis_base + static_cast<uint64_t>(expert) * t_stride),
                reinterpret_cast<const uint16_t*>(suh_base + static_cast<uint64_t>(expert) * suh_stride),
                reinterpret_cast<const uint16_t*>(svh_base + static_cast<uint64_t>(expert) * svh_stride),
                a1r->post_norm, dst, n_block, 1u, s, tid);
        }

        grid_barrier(a1r->ctrl, s.base_epoch + 2ull, tid, false);
    }

    {
        const auto* a2 = phase_ep4_args_ptr();
        const uint32_t num_experts = a2->workspace->ep4_owned_count;
        const uint32_t shared_tiles = a2->has_shared != 0u ? 20u : 0u;
        const uint32_t total_p2_tiles = shared_tiles + num_experts * 20u;
        for (;;) {
            if (tid == 0u) {
                s.tile = __scoped_atomic_fetch_add(&a2->ctrl->queue_p2, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            __syncthreads();
            const uint32_t tile = s.tile;
            if (tile >= total_p2_tiles) break;
            if (tile < shared_tiles) {
                if (a2->shared_nmajor != 0u) {
                    gemm_exl3_swiglu_k640_n128<true>(
                        a2->shared_down_trellis, a2->shared_down_suh, a2->shared_down_svh,
                        a2->workspace->ep4_shared_gate, a2->workspace->ep4_shared_up, a2->workspace->ep4_shared_out,
                        tile, a2->swiglu_bf16_intermediate, s, tid);
                } else {
                    gemm_exl3_swiglu_k640_n128<false>(
                        a2->shared_down_trellis, a2->shared_down_suh, a2->shared_down_svh,
                        a2->workspace->ep4_shared_gate, a2->workspace->ep4_shared_up, a2->workspace->ep4_shared_out,
                        tile, a2->swiglu_bf16_intermediate, s, tid);
                }
            } else {
                const uint32_t u = tile - shared_tiles;
                const uint32_t g = u / 20u;
                const uint32_t n_block = u - g * 20u;
                const uint32_t expert = a2->workspace->ep4_owned_expert[g];
                gemm_exl3_swiglu_k640_n128<false>(
                    reinterpret_cast<const uint32_t*>(a2->routed_down_trellis + static_cast<uint64_t>(expert) * a2->routed_down_trellis_stride),
                    reinterpret_cast<const uint16_t*>(a2->routed_down_suh + static_cast<uint64_t>(expert) * a2->routed_down_suh_stride),
                    reinterpret_cast<const uint16_t*>(a2->routed_down_svh + static_cast<uint64_t>(expert) * a2->routed_down_svh_stride),
                    a2->workspace->ep4_routed_gate[g], a2->workspace->ep4_routed_up[g],
                    a2->workspace->ep4_routed_out[g], n_block, a2->swiglu_bf16_intermediate, s, tid);
            }
        }

        grid_barrier(a2->ctrl, s.base_epoch + 3ull, tid, false);
    }

    {
        const auto* a3 = phase_ep4_args_ptr();
        if (tid == 0u) {
            s.owned_count = a3->workspace->ep4_owned_count;
            if (a3->has_shared != 0u) {
                const float g_logit = a3->ctrl->shared_logit;
                s.shared_gate = 1.0f / (1.0f + __expf(-g_logit));
            }
        }
        __syncthreads();
        if (tid < 40u) {
            const uint32_t f = cta * 40u + tid;
            const uint32_t cnt = s.owned_count;
            float acc = 0.0f;
            for (uint32_t g = 0u; g < cnt; ++g) {
                const float val = bf16_f32_ptr(&a3->workspace->ep4_routed_out[g][f]);
                acc = __fmaf_rn(a3->workspace->ep4_owned_weight[g], val, acc);
            }
            if (a3->has_shared != 0u) {
                const float sval = bf16_f32_ptr(&a3->workspace->ep4_shared_out[f]);
                acc = __fmaf_rn(s.shared_gate, sval, acc);
            }
            a3->combine_output[f] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(acc))};
        }
    }
}

bool moe_b1_persistent_ep4_m1_supported() {
    static std::atomic<int> cached[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev > 0;
    hipDeviceProp_t prop{};
    int blocks_per_mp = 0;
    const bool ok =
        hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.cooperativeLaunch &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_mp, moe_b1_persistent_ep4_kernel, kThreads, 0) == hipSuccess &&
        blocks_per_mp > 0 && prop.multiProcessorCount > 0 &&
        static_cast<uint64_t>(blocks_per_mp) * static_cast<uint64_t>(prop.multiProcessorCount) >= kGrid;
    cached[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

hipError_t launch_moe_b1_persistent_ep4_m1(const MoePersistentEp4B1Args& args, hipStream_t stream) {
    if (args.post_norm == nullptr || args.combine_output == nullptr ||
        args.router_weight == nullptr ||
        args.routed_gate_trellis == nullptr || args.routed_gate_suh == nullptr ||
        args.routed_gate_svh == nullptr || args.routed_up_trellis == nullptr ||
        args.routed_up_suh == nullptr || args.routed_up_svh == nullptr ||
        args.routed_down_trellis == nullptr || args.routed_down_suh == nullptr ||
        args.routed_down_svh == nullptr || args.ctrl == nullptr || args.workspace == nullptr)
        return hipErrorInvalidValue;
    if (args.expert_begin > kEp4EGlobal - kEp4ELocal) return hipErrorInvalidValue;
    if (args.has_shared != 0u) {
        if (args.shared_scale_weight == nullptr ||
            args.shared_gate_trellis == nullptr || args.shared_gate_suh == nullptr ||
            args.shared_gate_svh == nullptr || args.shared_up_trellis == nullptr ||
            args.shared_up_suh == nullptr || args.shared_up_svh == nullptr ||
            args.shared_down_trellis == nullptr || args.shared_down_suh == nullptr ||
            args.shared_down_svh == nullptr ||
            args.shared_gate_up_splits == 0u || args.shared_gate_up_splits > 2u) {
            return hipErrorInvalidValue;
        }
    }
    if (!moe_b1_persistent_ep4_m1_supported()) return hipErrorNotSupported;
    void* params[] = {const_cast<MoePersistentEp4B1Args*>(&args)};
    return hipLaunchCooperativeKernel(reinterpret_cast<const void*>(moe_b1_persistent_ep4_kernel),
                                      dim3(kGrid), dim3(kThreads), params, 0, stream);
}

hipError_t try_launch_moe_b1_persistent_ep4_m1(const MoePersistentEp4B1Args& args,
                                               hipStream_t stream, bool& launched) {
    launched = false;
    if (!moe_b1_persistent_ep4_m1_supported()) return hipSuccess;
    const auto err = launch_moe_b1_persistent_ep4_m1(args, stream);
    if (err == hipErrorCooperativeLaunchTooLarge || err == hipErrorNotSupported ||
        err == hipErrorLaunchOutOfResources || err == hipErrorInvalidConfiguration) {
        (void)hipGetLastError();
        return hipSuccess;
    }
    launched = err == hipSuccess;
    return err;
}

}
