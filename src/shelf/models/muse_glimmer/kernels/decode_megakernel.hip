#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/kernels/device/softmax.h>
#include <shelf/kernels/device/wave32_reduce.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/fused/detail/rotg4_encode.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <shelf/models/muse_glimmer/kernels/exl3_sdot4_device.h>
#include <shelf/models/muse_glimmer/kernels/megakernel.h>
#include <shelf/models/muse_glimmer/model/direct_forward.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace shelf::muse_glimmer {
namespace {

using namespace shelf::kernel;
using namespace shelf::kernel::exl3_detail;
using namespace shelf::kernel::exl3_detail::mul24;

constexpr std::uint32_t kGrid = 96u;
constexpr std::uint32_t kThreads = 256u;
constexpr std::uint32_t kTotalWaves = kGrid * 8u;
constexpr std::uint32_t kHidden = 6656u;
constexpr std::uint32_t kQuery = 4096u;
constexpr std::uint32_t kKv = 256u;
constexpr std::uint32_t kInter = 19968u;
constexpr std::uint32_t kHeadDim = 128u;
constexpr std::uint32_t kQHeads = 32u;
constexpr std::uint32_t kKvHeads = 2u;
constexpr std::uint32_t kQPerKv = 16u;
constexpr std::uint32_t kPageTokens = 16u;
constexpr std::uint32_t kMaxSplits = 48u;
constexpr std::uint32_t kRingCap = 2048u;
constexpr std::uint32_t kMaxCtrlPages = 65536u;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kSqrt128 = 11.313708498984761f;

constexpr std::uint32_t kProjN[kMuseProjCount] = {
    kQuery, kKv, kKv, kQuery, kHidden, kInter, kInter, kHidden};
constexpr std::uint32_t kProjK[kMuseProjCount] = {
    kHidden, kHidden, kHidden, kHidden, kQuery, kHidden, kHidden, kInter};

struct alignas(256) MuseWorkspace {
    alignas(128) std::uint32_t arrival;
    alignas(128) std::uint32_t epoch;
    alignas(128) MuseGlimmerMegakernelArgs args;
    alignas(128) std::uint32_t ring_tail[kKvHeads];
    alignas(128) std::uint32_t ctrl_pass[kKvHeads];
    alignas(128) float ctrl_hi[kKvHeads];
    alignas(128) float base_lse[kKvHeads][kQPerKv];
    alignas(128) float tail_risk_max;
    alignas(16) std::uint32_t ring_pages[kKvHeads][kRingCap];
    alignas(16) float ctrl_scores[kKvHeads][kMaxCtrlPages];
    alignas(16) bf16_t hidden[kHidden];
    alignas(16) bf16_t norm[kHidden];
    alignas(16) bf16_t ar[kHidden];
    alignas(16) bf16_t q[kQuery];
    alignas(16) bf16_t k[kKv];
    alignas(16) bf16_t v[kKv];
    alignas(16) bf16_t attn_gate[kQuery];
    alignas(16) bf16_t q_ready[kQuery];
    alignas(16) bf16_t k_ready[kKv];
    alignas(16) bf16_t gated_ctx[kQuery];
    alignas(16) bf16_t mlp_gate[kInter];
    alignas(16) bf16_t mlp_up[kInter];
    alignas(16) std::int8_t codes[4][kInter];
    alignas(16) float scales[4][kInter / 128u];
    alignas(16) float accum[163840];
    alignas(16) float attn_out_part[kQHeads][kMaxSplits][kHeadDim];
    alignas(16) float attn_m_part[kQHeads][kMaxSplits];
    alignas(16) float attn_l_part[kQHeads][kMaxSplits];
};

template <class T>
__device__ __forceinline__ T vector_live(T value) {
    asm volatile("" : "+v"(value));
    return value;
}

__device__ __forceinline__ float load_bf16(const bf16_t* ptr, std::uint32_t i) {
    return bf16_to_f32(ptr[i]);
}

__device__ __forceinline__ bf16_t to_bf16(float x) {
    return bf16_t{f32_to_bf16_rne_device(x)};
}

__device__ __forceinline__ void grid_barrier(MuseWorkspace& w, std::uint32_t epoch) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0u) {
        const std::uint32_t old = __scoped_atomic_fetch_add(
            &w.arrival, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (old == epoch * kGrid - 1u) {
            __scoped_atomic_store_n(&w.epoch, epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(&w.epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < epoch) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

struct MuseProjection {
    const std::uint16_t* trellis;
    const std::uint16_t* suh;
    const std::uint16_t* svh;
    std::uint32_t k;
    std::uint32_t n;
    std::uint32_t bits;
    std::uint32_t splits;
};

__device__ __forceinline__ MuseProjection make_proj(
    const MuseGlimmerLayerDesc& l, std::uint32_t p) {
    return {l.trellis[p], l.suh[p], l.svh[p],
            kProjK[p], kProjN[p], l.bits[p], l.splits[p]};
}

__device__ __forceinline__ float inverse_rms_hidden(
    const bf16_t* in, float eps, float* partial) {
    const std::uint32_t t = threadIdx.x;
    float sum = 0.0f;
    for (std::uint32_t i = t; i < kHidden; i += kThreads) {
        const float x = load_bf16(in, i);
        sum += x * x;
    }
    partial[t] = sum;
    __syncthreads();
    for (std::uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (t < s) partial[t] += partial[t + s];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / static_cast<float>(kHidden) + eps);
    __syncthreads();
    return inv;
}

__device__ __forceinline__ void rmsnorm_oneplus_hidden(
    const bf16_t* in, const bf16_t* param, bf16_t* dst, float eps,
    float* partial, const bf16_t* residual = nullptr) {
    const float inv = inverse_rms_hidden(in, eps, partial);
    for (std::uint32_t i = threadIdx.x; i < kHidden; i += kThreads) {
        const float n = (load_bf16(in, i) * inv) * (1.0f + load_bf16(param, i));
        dst[i] = residual == nullptr ? to_bf16(n) : to_bf16(load_bf16(residual, i) + bf16_to_f32(to_bf16(n)));
    }
}

__device__ __forceinline__ void rotate_in_2g(
    const MuseProjection& p, const bf16_t* in, const bf16_t* up,
    std::int8_t* codes, float* scales, std::uint32_t g, float* shared, float* peaks) {
    const std::uint32_t t = threadIdx.x & 127u;
    const std::uint32_t group = g + (threadIdx.x >> 7u);
    const std::uint32_t col = group * 128u + t;
    const bool valid = group < p.k / 128u;
    float v = 0.0f;
    if (valid) {
        v = load_bf16(in, col);
        if (up != nullptr) {
            const float sig = v / (1.0f + __expf(-v));
            v = sig * load_bf16(up, col);
        }
        v *= f16_bits_to_f32(p.suh[col]);
    }
    v = fwht128_smem(v, shared + (threadIdx.x & 128u), t) * kInvSqrt128;
    float peak = device::wave32_max(fabsf(v));
    if ((t & 31u) == 0u) peaks[threadIdx.x >> 5u] = peak;
    __syncthreads();
    const float* four = peaks + ((threadIdx.x >> 7u) * 4u);
    peak = fmaxf(fmaxf(four[0], four[1]), fmaxf(four[2], four[3]));
    const float scale = peak / 127.0f;
    if (valid) {
        const float q = scale > 0.0f ? fminf(fmaxf(rintf(v / scale), -128.0f), 127.0f) : 0.0f;
        codes[col] = static_cast<std::int8_t>(static_cast<std::int32_t>(q));
        if (t == 0u) scales[group] = scale;
    }
    __syncthreads();
}

__device__ __forceinline__ void run_gemv_wave_task(
    const MuseProjection& p, const std::int8_t* codes, const float* scales,
    float* tmp, std::uint32_t task, std::uint32_t lane) {
    const std::uint32_t n_tiles = p.n >> 4u;
    const std::uint32_t split = task / n_tiles;
    const std::uint32_t nt = task - split * n_tiles;
    const std::uint32_t k_groups = p.k >> 7u;
    const std::uint32_t per_split = (k_groups + p.splits - 1u) / p.splits;
    const std::uint32_t kc0 = split * per_split;
    const std::uint32_t kc1 = min(k_groups, kc0 + per_split);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(p.trellis);
    const auto* q_u32 = reinterpret_cast<const std::uint32_t*>(codes);
    float val = 0.0f;
    if (p.bits == 4u) {
        val = detail::exl3_sdot4_wave_b1<4u>(trellis, q_u32, scales, p.k, nt, kc0, kc1, lane);
    } else {
        val = detail::exl3_sdot4_wave_b1<5u>(trellis, q_u32, scales, p.k, nt, kc0, kc1, lane);
    }
    if ((lane >> 4u) == 0u) {
        tmp[static_cast<std::size_t>(split) * p.n + nt * 16u + (lane & 15u)] = val;
    }
}

__device__ __forceinline__ void rotate_out_group(
    const MuseProjection& p, const float* tmp, bf16_t* out, std::uint32_t group) {
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t col = group * 128u + lane * 4u;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (std::uint32_t split = 0u; split < p.splits; ++split) {
        const float4 y = *reinterpret_cast<const float4*>(tmp + static_cast<std::size_t>(split) * p.n + col);
        v0 += y.x;
        v1 += y.y;
        v2 += y.z;
        v3 += y.w;
    }
    fwht128(v0, v1, v2, v3, lane);
    out[col + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(p.svh[col + 0u]));
    out[col + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(p.svh[col + 1u]));
    out[col + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(p.svh[col + 2u]));
    out[col + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(p.svh[col + 3u]));
}

__device__ __forceinline__ void weightless_norm_rope_head_warp(
    const bf16_t* in, bf16_t* out, float eps, bool apply_rope,
    const double* rope_inv, std::uint32_t pos) {
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t d0 = lane * 2u;
    const float a0 = load_bf16(in, d0);
    const float a1 = load_bf16(in, d0 + 1u);
    const float b0 = load_bf16(in, d0 + 64u);
    const float b1 = load_bf16(in, d0 + 65u);
    const float sq = device::wave32_sum(a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1);
    const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float na0 = a0 * inv;
    float na1 = a1 * inv;
    float nb0 = b0 * inv;
    float nb1 = b1 * inv;
    if (apply_rope) {
        const float ang0 = static_cast<float>(pos) * static_cast<float>(rope_inv[d0]);
        const float ang1 = static_cast<float>(pos) * static_cast<float>(rope_inv[d0 + 1u]);
        const float c0 = cosf(ang0);
        const float s0 = sinf(ang0);
        const float c1 = cosf(ang1);
        const float s1 = sinf(ang1);
        out[d0] = to_bf16(na0 * c0 - nb0 * s0);
        out[d0 + 1u] = to_bf16(na1 * c1 - nb1 * s1);
        out[d0 + 64u] = to_bf16(nb0 * c0 + na0 * s0);
        out[d0 + 65u] = to_bf16(nb1 * c1 + na1 * s1);
    } else {
        out[d0] = to_bf16(na0);
        out[d0 + 1u] = to_bf16(na1);
        out[d0 + 64u] = to_bf16(nb0);
        out[d0 + 65u] = to_bf16(nb1);
    }
}

template <std::uint32_t kKBits>
__device__ __forceinline__ void kv_append_rotg4_warp(
    const state::PagedKVPoolRotG4View& kv, std::uint32_t layer, std::uint32_t phys,
    std::uint32_t pos, std::uint32_t kvh, const bf16_t* k_vec, const bf16_t* v_vec) {
    using namespace shelf::kernel::detail::rotg4;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t d0 = lane * 4u;
    const std::uint32_t page_off = pos % kPageTokens;

    float kx[4];
    float vx[4];
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        kx[e] = load_bf16(k_vec, d0 + e) * sign_of(d0 + e, kSaltKQ);
        vx[e] = load_bf16(v_vec, d0 + e) * sign_of(d0 + e, kSaltVO);
    }
    wht128_warp(kx, lane);
    wht128_warp(vx, lane);

    const std::uint32_t sid =
        (kv.format.sink_tokens > 0u && pos < kv.format.sink_tokens &&
         kv.page_sink_ids != nullptr && kv.sink_slots > 0u &&
         page_off < kv.sink_slot_tokens)
            ? kv.page_sink_ids[phys]
            : 0xFFFFFFFFu;
    if (sid < kv.sink_slots && kv.k_sink_pool != nullptr && kv.v_sink_pool != nullptr) {
        const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(kKvHeads) * kHeadDim;
        const std::uint64_t sink_elems_slot =
            static_cast<std::uint64_t>(kv.sink_slot_tokens) * sink_elems_tok;
        const std::uint64_t sink_elems_layer =
            static_cast<std::uint64_t>(kv.sink_slots) * sink_elems_slot;
        const std::uint64_t soff =
            static_cast<std::uint64_t>(layer) * sink_elems_layer +
            static_cast<std::uint64_t>(sid) * sink_elems_slot +
            static_cast<std::uint64_t>(page_off) * sink_elems_tok +
            static_cast<std::uint64_t>(kvh) * kHeadDim + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            kv.k_sink_pool[soff + e] = __half_as_ushort(__float2half(kx[e]));
            kv.v_sink_pool[soff + e] = __half_as_ushort(__float2half(vx[e]));
        }
    }

    const std::uint32_t vram_pages = kv.vram_num_pages != 0u ? kv.vram_num_pages : kv.num_pages;
    const std::uint32_t vphys = vector_live(phys);
    const bool is_host = (kv.k_host_pool != nullptr && kv.v_host_pool != nullptr && vphys >= vram_pages);
    const std::uint32_t local_page = is_host ? (vphys - vram_pages) : vphys;
    const std::uint32_t stride_pages = is_host ? kv.host_num_pages : vram_pages;
    const std::uint64_t vecs_per_layer =
        static_cast<std::uint64_t>(stride_pages) * kPageTokens * kKvHeads;
    const std::uint64_t vec =
        static_cast<std::uint64_t>(vector_live(layer)) * vecs_per_layer +
        (static_cast<std::uint64_t>(local_page) * kPageTokens + page_off) * kKvHeads + kvh;
    constexpr std::uint32_t kKSlotBytes = (kKBits == 5u) ? 88u : 72u;
    constexpr std::uint32_t kVSlotBytes = 72u;
    std::uint8_t* k_dst = (is_host ? kv.k_host_pool : kv.k_pool) + vec * kKSlotBytes;
    std::uint8_t* v_dst = (is_host ? kv.v_host_pool : kv.v_pool) + vec * kVSlotBytes;

    encode_rotg4_128_warp<kKBits>(kx, lane, k_dst);
    encode_rotg4_128_warp<4u>(vx, lane, v_dst);
}

__device__ __forceinline__ void update_centroid_inline_warp(
    const MuseGlimmerMegakernelArgs& a, std::uint32_t global_layer_idx,
    std::uint32_t phys, std::uint32_t pos, std::uint32_t kvh, const bf16_t* k_vec) {
    if (a.sparse_k_centroid == nullptr || a.sparse_k_radius == nullptr ||
        global_layer_idx >= a.sparse_num_global_layers || phys >= a.sparse_kv_num_pages) {
        return;
    }
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t d0 = lane * 4u;
    const std::size_t head_idx =
        (static_cast<std::size_t>(global_layer_idx) * a.sparse_kv_num_pages + phys) * kKvHeads + kvh;
    const std::size_t off = head_idx * kHeadDim + d0;
    const std::uint32_t page_off = pos % kPageTokens;
    if (page_off == 0u) {
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            a.sparse_k_centroid[off + e] = k_vec[d0 + e];
        }
        if (lane == 0u) a.sparse_k_radius[head_idx] = 0.0f;
    } else {
        const float inv_next = 1.0f / static_cast<float>(page_off + 1u);
        float dsq = 0.0f;
        float mu[4];
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            const float old_m = load_bf16(a.sparse_k_centroid, off + e);
            const float delta = (load_bf16(k_vec, d0 + e) - old_m) * inv_next;
            mu[e] = old_m + delta;
            dsq += delta * delta;
        }
        const float dnorm = sqrtf(device::wave32_sum(dsq));
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            a.sparse_k_centroid[off + e] = to_bf16(mu[e]);
        }
        if (lane == 0u) {
            const float old_r = a.sparse_k_radius[head_idx];
            a.sparse_k_radius[head_idx] = fmaxf(old_r + dnorm, static_cast<float>(page_off) * dnorm);
        }
    }
}

template <bool kIsRotG4, std::uint32_t kKBits>
__device__ __forceinline__ void attend_page_16q(
    const MuseGlimmerMegakernelArgs& a, std::uint32_t layer, std::uint32_t phys,
    std::uint32_t page_start, std::uint32_t min_pos, std::uint32_t vis_tokens,
    std::uint32_t kvh, float sm_scale,
    const float (&qr0)[4], const float (&qr1)[4],
    float (&acc0)[4], float& m0, float& l0,
    float (&acc1)[4], float& m1, float& l1,
    float (&k_lds)[8][132], float (&v_lds)[8][132]) {
    using namespace shelf::kernel::detail::rotg4;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t d0 = lane * 4u;
    const float scale_log2 = sm_scale * kLog2E;

    for (std::uint32_t half = 0u; half < 2u; ++half) {
        const std::uint32_t tok_ld = half * 8u + wave;
        const std::uint32_t p_ld = page_start + tok_ld;
        float kval[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float vval[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p_ld >= min_pos && p_ld < vis_tokens) {
            if constexpr (kIsRotG4) {
                const auto& kv = a.kv_rotg4;
                const std::uint32_t vphys = vector_live(phys);
                const std::uint32_t vlayer = vector_live(layer);
                const std::uint32_t vram_pages = kv.vram_num_pages != 0u ? kv.vram_num_pages : kv.num_pages;
                const bool is_host = (kv.k_host_pool != nullptr && kv.v_host_pool != nullptr && vphys >= vram_pages);
                const std::uint32_t local_page = is_host ? (vphys - vram_pages) : vphys;
                const std::uint32_t stride_pages = is_host ? kv.host_num_pages : vram_pages;
                const std::uint64_t vecs_per_layer =
                    static_cast<std::uint64_t>(stride_pages) * kPageTokens * kKvHeads;
                constexpr std::uint32_t kKSlotBytes = (kKBits == 5u) ? 88u : 72u;
                constexpr std::uint32_t kVSlotBytes = 72u;
                const std::uint32_t sid =
                    (kv.format.sink_tokens > 0u && p_ld < kv.format.sink_tokens &&
                     kv.page_sink_ids != nullptr && kv.sink_slots > 0u &&
                     tok_ld < kv.sink_slot_tokens)
                        ? kv.page_sink_ids[vphys]
                        : 0xFFFFFFFFu;
                if (sid < kv.sink_slots && kv.k_sink_pool != nullptr && kv.v_sink_pool != nullptr) {
                    const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(kKvHeads) * kHeadDim;
                    const std::uint64_t sink_elems_slot =
                        static_cast<std::uint64_t>(kv.sink_slot_tokens) * sink_elems_tok;
                    const std::uint64_t sink_elems_layer =
                        static_cast<std::uint64_t>(kv.sink_slots) * sink_elems_slot;
                    const std::uint64_t soff =
                        static_cast<std::uint64_t>(vlayer) * sink_elems_layer +
                        static_cast<std::uint64_t>(sid) * sink_elems_slot +
                        static_cast<std::uint64_t>(tok_ld) * sink_elems_tok +
                        static_cast<std::uint64_t>(kvh) * kHeadDim + d0;
                    #pragma unroll
                    for (std::uint32_t e = 0u; e < 4u; ++e) {
                        kval[e] = __half2float(__ushort_as_half(kv.k_sink_pool[soff + e]));
                        vval[e] = __half2float(__ushort_as_half(kv.v_sink_pool[soff + e]));
                    }
                } else {
                    const std::uint64_t vec =
                        static_cast<std::uint64_t>(vlayer) * vecs_per_layer +
                        (static_cast<std::uint64_t>(local_page) * kPageTokens + tok_ld) * kKvHeads + kvh;
                    decode_rotg4_128_rot4(
                        (is_host ? kv.k_host_pool : kv.k_pool) + vec * kKSlotBytes,
                        kKBits, lane, kval);
                    decode_rotg4_128_rot4(
                        (is_host ? kv.v_host_pool : kv.v_pool) + vec * kVSlotBytes,
                        4u, lane, vval);
                }
            } else {
                const std::uint64_t base =
                    static_cast<std::uint64_t>(layer) * a.kv_bf16.elems_per_layer +
                    static_cast<std::uint64_t>(phys) * a.kv_bf16.elems_per_page +
                    static_cast<std::uint64_t>(tok_ld) * a.kv_bf16.elems_per_token +
                    static_cast<std::uint64_t>(kvh) * kHeadDim + d0;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    kval[e] = load_bf16(a.kv_bf16.k_pool, base + e);
                    vval[e] = load_bf16(a.kv_bf16.v_pool, base + e);
                }
            }
        }
        *reinterpret_cast<float4*>(&k_lds[wave][d0]) = make_float4(kval[0], kval[1], kval[2], kval[3]);
        *reinterpret_cast<float4*>(&v_lds[wave][d0]) = make_float4(vval[0], vval[1], vval[2], vval[3]);
        __syncthreads();

        for (std::uint32_t sub = 0u; sub < 8u; ++sub) {
            const std::uint32_t p = page_start + half * 8u + sub;
            if (p < min_pos || p >= vis_tokens) continue;
            const float4 kf = *reinterpret_cast<const float4*>(&k_lds[sub][d0]);
            const float4 vf = *reinterpret_cast<const float4*>(&v_lds[sub][d0]);
            const float dot0 = qr0[0] * kf.x + qr0[1] * kf.y + qr0[2] * kf.z + qr0[3] * kf.w;
            const float dot1 = qr1[0] * kf.x + qr1[1] * kf.y + qr1[2] * kf.z + qr1[3] * kf.w;
            const float s0 = device::wave32_sum(dot0) * scale_log2;
            const float s1 = device::wave32_sum(dot1) * scale_log2;

            const float m0_new = fmaxf(m0, s0);
            const float a0 = (m0 > -1e29f)
                ? ((m0_new == m0) ? 1.0f : device::fast_exp2_f32(m0 - m0_new))
                : 0.0f;
            const float w0 = device::fast_exp2_f32(s0 - m0_new);
            l0 = l0 * a0 + w0;
            m0 = m0_new;
            acc0[0] = acc0[0] * a0 + w0 * vf.x;
            acc0[1] = acc0[1] * a0 + w0 * vf.y;
            acc0[2] = acc0[2] * a0 + w0 * vf.z;
            acc0[3] = acc0[3] * a0 + w0 * vf.w;

            const float m1_new = fmaxf(m1, s1);
            const float a1 = (m1 > -1e29f)
                ? ((m1_new == m1) ? 1.0f : device::fast_exp2_f32(m1 - m1_new))
                : 0.0f;
            const float w1 = device::fast_exp2_f32(s1 - m1_new);
            l1 = l1 * a1 + w1;
            m1 = m1_new;
            acc1[0] = acc1[0] * a1 + w1 * vf.x;
            acc1[1] = acc1[1] * a1 + w1 * vf.y;
            acc1[2] = acc1[2] * a1 + w1 * vf.z;
            acc1[3] = acc1[3] * a1 + w1 * vf.w;
        }
        __syncthreads();
    }
}

template <bool kIsRotG4>
__device__ __forceinline__ void load_q_rot_pair(
    const bf16_t* q_ready, std::uint32_t qh0, std::uint32_t qh1,
    std::uint32_t lane, float (&qr0)[4], float (&qr1)[4]) {
    const std::uint32_t d0 = lane * 4u;
    if constexpr (kIsRotG4) {
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            const float sg = shelf::kernel::detail::rotg4::sign_of(d0 + e, shelf::kernel::detail::rotg4::kSaltKQ);
            qr0[e] = load_bf16(q_ready, qh0 * kHeadDim + d0 + e) * sg;
            qr1[e] = load_bf16(q_ready, qh1 * kHeadDim + d0 + e) * sg;
        }
        shelf::kernel::detail::rotg4::wht128_warp(qr0, lane);
        shelf::kernel::detail::rotg4::wht128_warp(qr1, lane);
    } else {
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            qr0[e] = load_bf16(q_ready, qh0 * kHeadDim + d0 + e);
            qr1[e] = load_bf16(q_ready, qh1 * kHeadDim + d0 + e);
        }
    }
}

template <bool kIsRotG4, std::uint32_t kKBits>
__global__ __launch_bounds__(kThreads, 3)
void muse_glimmer_persistent_decode_kernel(MuseWorkspace* ws_ptr) {
    __shared__ alignas(16) std::uint8_t s_args_buf[sizeof(MuseGlimmerMegakernelArgs)];
    __shared__ MuseGlimmerLayerDesc s_ld;
    __shared__ struct {
        const std::uint32_t* table;
        std::uint32_t pos;
        std::uint32_t cur_phys;
        std::uint32_t max_pages;
        std::uint32_t vis_tokens;
        std::uint32_t total_vis_pages;
        std::uint32_t valid;
    } s_ctx;
    __shared__ union {
        struct {
            float shared[256];
            float peaks[8];
        } rot;
        struct {
            float k_lds[8][132];
            float v_lds[8][132];
        } attn;
        struct {
            bf16_t q[16][128];
            float lse[16];
            float red_f[8];
            std::uint32_t red_u[8];
            float tau;
            std::uint32_t stop;
        } ctrl;
        struct {
            float out[8][128];
            float m[8];
            float l[8];
        } red;
    } smem;

    const std::uint32_t t = threadIdx.x;
    const std::uint32_t b = blockIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;
    const std::uint32_t gwave = b * 8u + wave;

    {
        const auto* src_u32 = reinterpret_cast<const std::uint32_t*>(&ws_ptr->args);
        auto* dst_u32 = reinterpret_cast<std::uint32_t*>(s_args_buf);
        constexpr std::uint32_t kArgsWords = sizeof(MuseGlimmerMegakernelArgs) / sizeof(std::uint32_t);
        for (std::uint32_t i = t; i < kArgsWords; i += kThreads) {
            dst_u32[i] = src_u32[i];
        }
    }
    __syncthreads();
    if (t == 0u) {
        const auto& a0 = *reinterpret_cast<const MuseGlimmerMegakernelArgs*>(s_args_buf);
        const std::uint32_t pos0 = *a0.positions;
        const std::uint32_t slot0 = *a0.slots;
        const std::uint32_t cur_lp0 = pos0 / kPageTokens;
        const std::uint32_t max_p0 = kIsRotG4 ? a0.kv_rotg4.num_pages : a0.kv_bf16.num_pages;
        std::uint32_t ok0 = 0u;
        const std::uint32_t* tbl0 = nullptr;
        std::uint32_t cphys0 = 0u;
        if (slot0 < a0.table.max_sequences && cur_lp0 < a0.table.block_table_stride) {
            tbl0 = a0.table.block_tables + static_cast<std::size_t>(slot0) * a0.table.block_table_stride;
            cphys0 = tbl0[cur_lp0];
            if (cphys0 < max_p0) ok0 = 1u;
        }
        s_ctx.table = tbl0;
        s_ctx.pos = pos0;
        s_ctx.cur_phys = cphys0;
        s_ctx.max_pages = max_p0;
        s_ctx.vis_tokens = pos0 + 1u;
        s_ctx.total_vis_pages = (pos0 + kPageTokens) / kPageTokens;
        s_ctx.valid = ok0;
        if (ok0 == 0u && b == 0u) atomicOr(a0.error_word, 1u);
    }
    __syncthreads();
    if (s_ctx.valid == 0u) return;

    const MuseGlimmerMegakernelArgs& a =
        *vector_live(reinterpret_cast<const MuseGlimmerMegakernelArgs*>(s_args_buf));
    auto& w = *vector_live(ws_ptr);

    std::uint32_t epoch = 0u;
    if (b == 0u && t == 0u && a.sparse_risk_enable != 0u) {
        w.tail_risk_max = 0.0f;
    }
    if (b == 0u) {
        for (std::uint32_t i = t; i < kHidden; i += kThreads) {
            w.hidden[i] = a.input[i];
        }
    }
    grid_barrier(w, ++epoch);

    for (std::uint32_t layer = 0u; layer < a.layer_count; ++layer) {
        if (t == 0u) {
            s_ld = a.layers[layer];
        }
        __syncthreads();
        const MuseGlimmerLayerDesc& l = *vector_live(&s_ld);
        const std::uint32_t pos = vector_live(s_ctx.pos);
        const std::uint32_t cur_phys = vector_live(s_ctx.cur_phys);
        const std::uint32_t max_pages = vector_live(s_ctx.max_pages);
        const std::uint32_t vis_tokens = vector_live(s_ctx.vis_tokens);
        const std::uint32_t total_vis_pages = vector_live(s_ctx.total_vis_pages);
        const std::uint32_t* table = vector_live(s_ctx.table);

        if (b == 0u) {
            rmsnorm_oneplus_hidden(w.hidden, l.input_layernorm, w.norm, a.rms_norm_eps, smem.rot.shared);
        }
        grid_barrier(w, ++epoch);

#pragma nounroll
        for (std::uint32_t stage = 0u; stage < 4u; ++stage) {
            const std::uint32_t first = stage == 0u ? kMuseQ :
                                        stage == 1u ? kMuseO :
                                        stage == 2u ? kMuseMlpGate : kMuseMlpDown;
            const std::uint32_t count = stage == 0u ? 4u :
                                        stage == 2u ? 2u : 1u;
            const std::uint32_t groups_per_proj = kProjK[first] / 256u;
            const std::uint32_t total_rot_tasks = groups_per_proj * count;
            for (std::uint32_t rt = b; rt < total_rot_tasks; rt += kGrid) {
                const std::uint32_t p = rt / groups_per_proj;
                const std::uint32_t grp2 = rt % groups_per_proj;
                const bf16_t* x = (stage == 1u) ? w.gated_ctx :
                                  (stage == 3u) ? w.mlp_gate : w.norm;
                const bf16_t* up = (stage == 3u) ? w.mlp_up : nullptr;
                rotate_in_2g(make_proj(l, first + p), x, up,
                             w.codes[p], w.scales[p], grp2 * 2u,
                             smem.rot.shared, smem.rot.peaks);
            }
            grid_barrier(w, ++epoch);

            std::uint32_t task_base = 0u;
            std::uint32_t accum_base = 0u;
#pragma nounroll
            for (std::uint32_t p = 0u; p < count; ++p) {
                const auto pr = make_proj(l, first + p);
                const std::uint32_t tasks = (pr.n >> 4u) * pr.splits;
                const std::uint32_t end = task_base + tasks;
                const std::uint32_t first_round = (task_base / kTotalWaves) * kTotalWaves;
                for (std::uint32_t wt = first_round + gwave; wt < end; wt += kTotalWaves) {
                    if (wt >= task_base) {
                        run_gemv_wave_task(pr, w.codes[p], w.scales[p], w.accum + accum_base,
                                           wt - task_base, lane);
                    }
                }
                task_base = end;
                accum_base += pr.n * pr.splits;
            }
            grid_barrier(w, ++epoch);

            if (stage == 0u) {
                const auto pq = make_proj(l, kMuseQ);
                const auto pk = make_proj(l, kMuseK);
                const auto pv = make_proj(l, kMuseV);
                const auto pg = make_proj(l, kMuseAttnGate);
                const std::uint32_t off_k = pq.n * pq.splits;
                const std::uint32_t off_v = off_k + pk.n * pk.splits;
                const std::uint32_t off_g = off_v + pv.n * pv.splits;
                if (gwave < 32u) {
                    rotate_out_group(pq, w.accum, w.q, gwave);
                } else if (gwave < 64u) {
                    rotate_out_group(pg, w.accum + off_g, w.attn_gate, gwave - 32u);
                } else if (gwave < 66u) {
                    rotate_out_group(pk, w.accum + off_k, w.k, gwave - 64u);
                } else if (gwave < 68u) {
                    rotate_out_group(pv, w.accum + off_v, w.v, gwave - 66u);
                }
                grid_barrier(w, ++epoch);

                const double* rope_inv =
                    (l.apply_rope != 0u && a.rope_inv_freq != nullptr)
                        ? (a.rope_inv_freq + static_cast<std::size_t>(l.rope_table_index) * a.rope_table_stride)
                        : nullptr;
                if (gwave < kQHeads) {
                    weightless_norm_rope_head_warp(
                        w.q + gwave * kHeadDim, w.q_ready + gwave * kHeadDim,
                        a.rms_norm_eps, l.apply_rope != 0u, rope_inv, pos);
                } else if (gwave < kQHeads + kKvHeads) {
                    const std::uint32_t kvh = gwave - kQHeads;
                    weightless_norm_rope_head_warp(
                        w.k + kvh * kHeadDim, w.k_ready + kvh * kHeadDim,
                        a.rms_norm_eps, l.apply_rope != 0u, rope_inv, pos);
                    if constexpr (kIsRotG4) {
                        kv_append_rotg4_warp<kKBits>(a.kv_rotg4, layer, cur_phys, pos, kvh,
                                                     w.k_ready + kvh * kHeadDim,
                                                     w.v + kvh * kHeadDim);
                    } else {
                        const std::uint32_t page_off = pos % kPageTokens;
                        const std::uint64_t base =
                            static_cast<std::uint64_t>(layer) * a.kv_bf16.elems_per_layer +
                            static_cast<std::uint64_t>(cur_phys) * a.kv_bf16.elems_per_page +
                            static_cast<std::uint64_t>(page_off) * a.kv_bf16.elems_per_token +
                            static_cast<std::uint64_t>(kvh) * kHeadDim + lane * 4u;
                        #pragma unroll
                        for (std::uint32_t e = 0u; e < 4u; ++e) {
                            a.kv_bf16.k_pool[base + e] = w.k_ready[kvh * kHeadDim + lane * 4u + e];
                            a.kv_bf16.v_pool[base + e] = w.v[kvh * kHeadDim + lane * 4u + e];
                        }
                    }
                    if (l.sliding_window == 0u) {
                        update_centroid_inline_warp(
                            a, l.global_layer_index, cur_phys, pos, kvh,
                            w.k_ready + kvh * kHeadDim);
                    }
                } else if (b == (kGrid - 1u) && t == 0u) {
                    for (std::uint32_t kh = 0u; kh < kKvHeads; ++kh) {
                        w.ring_tail[kh] = 0u;
                        w.ctrl_pass[kh] = 0u;
                        w.ctrl_hi[kh] = -1e30f;
                        for (std::uint32_t g = 0u; g < kQPerKv; ++g) {
                            w.base_lse[kh][g] = -1e30f;
                        }
                    }
                }
                grid_barrier(w, ++epoch);

                const std::uint32_t min_pos =
                    (l.sliding_window != 0u && vis_tokens > l.sliding_window)
                        ? (vis_tokens - l.sliding_window)
                        : 0u;
                const std::uint32_t first_page = min_pos / kPageTokens;
                const std::uint32_t vis_pages_span = total_vis_pages - first_page;

                const bool use_sparse_ctrl =
                    (a.sparse_decode_enabled != 0u) &&
                    (l.sliding_window == 0u) &&
                    (a.sparse_force_all_pages != 0u || vis_tokens > a.sparse_min_context) &&
                    (a.sparse_k_centroid != nullptr) &&
                    (a.sparse_k_radius != nullptr) &&
                    (l.global_layer_index < a.sparse_num_global_layers) &&
                    (total_vis_pages > a.sparse_sink_pages + a.sparse_local_pages + 4u) &&
                    ((total_vis_pages - a.sparse_sink_pages - a.sparse_local_pages) <= kMaxCtrlPages) &&
                    (a.sparse_force_all_pages == 0u ||
                     (total_vis_pages - a.sparse_sink_pages - a.sparse_local_pages) <= kRingCap);

                const std::uint32_t kvh = b / kMaxSplits;
                const std::uint32_t local_b = b - kvh * kMaxSplits;
                const std::uint32_t split = local_b;
                const std::uint32_t qh0 = kvh * kQPerKv + wave;
                const std::uint32_t qh1 = qh0 + 8u;
                float qr0[4], qr1[4];
                load_q_rot_pair<kIsRotG4>(w.q_ready, qh0, qh1, lane, qr0, qr1);

                float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float m0 = -1e30f, l0 = 0.0f;
                float m1 = -1e30f, l1 = 0.0f;

                if (use_sparse_ctrl) {
                    const std::uint32_t sink_p = vector_live(a.sparse_sink_pages);
                    const std::uint32_t local_begin = vector_live(total_vis_pages - a.sparse_local_pages);
                    const std::uint32_t far_cnt = vector_live(local_begin - sink_p);
                    const std::uint32_t scaled_cap =
                        (a.sparse_topk_auto_scale != 0u)
                            ? max(a.sparse_topk_max_pages, far_cnt >> 5u)
                            : a.sparse_topk_max_pages;
                    const std::uint32_t ring_cap_eff =
                        vector_live((a.sparse_force_all_pages != 0u) ? kRingCap : min(kRingCap, scaled_cap));
                    const std::uint32_t prot_total = sink_p + a.sparse_local_pages;

                    for (std::uint32_t pi = split; pi < prot_total; pi += kMaxSplits) {
                        const std::uint32_t lp = (pi < sink_p) ? pi : (local_begin + (pi - sink_p));
                        const std::uint32_t phys = table[lp];
                        if (phys >= max_pages) {
                            if (t == 0u) atomicOr(a.error_word, 1u);
                            break;
                        }
                        attend_page_16q<kIsRotG4, kKBits>(
                            a, layer, phys, lp * kPageTokens, min_pos, vis_tokens, kvh, a.sm_scale,
                            qr0, qr1, acc0, m0, l0, acc1, m1, l1, smem.attn.k_lds, smem.attn.v_lds);
                    }

                    if (lane == 0u) {
                        auto publish_lse = [&](std::uint32_t g_loc, float mv, float lv) {
                            if (lv > 0.0f && mv > -1e29f) {
                                const float lse_val = mv + log2f(lv);
                                int* lse_int = reinterpret_cast<int*>(&w.base_lse[kvh][g_loc]);
                                int cur = __scoped_atomic_load_n(lse_int, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                                while (__int_as_float(cur) < lse_val) {
                                    const int desired = __float_as_int(lse_val);
                                    if (__scoped_atomic_compare_exchange_n(
                                            lse_int, &cur, desired, true, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED,
                                            __MEMORY_SCOPE_DEVICE)) {
                                        break;
                                    }
                                }
                            }
                        };
                        publish_lse(wave, m0, l0);
                        publish_lse(wave + 8u, m1, l1);
                    }
                    grid_barrier(w, ++epoch);

                    const float eps = fmaxf(a.sparse_top_p_eps, 1e-5f);
                    const float floor_margin = -log2f(static_cast<float>(far_cnt) * 16.0f / eps);

                    if (a.sparse_force_all_pages != 0u) {
                        if (local_b == 0u && t == 0u) {
                            const std::uint32_t lim = min(far_cnt, ring_cap_eff);
                            for (std::uint32_t fi = 0u; fi < lim; ++fi) {
                                w.ring_pages[kvh][fi] = sink_p + fi;
                            }
                            w.ring_tail[kvh] = lim;
                        }
                        grid_barrier(w, ++epoch);
                    } else {
                        for (std::uint32_t i = t; i < kQPerKv * kHeadDim; i += kThreads) {
                            smem.ctrl.q[i / kHeadDim][i % kHeadDim] =
                                w.q_ready[(kvh * kQPerKv + (i / kHeadDim)) * kHeadDim + (i % kHeadDim)];
                        }
                        if (t < kQPerKv) {
                            smem.ctrl.lse[t] = w.base_lse[kvh][t];
                        }
                        __syncthreads();

                        const float scale_log2 = a.sm_scale * kLog2E;
                        const std::uint32_t d0 = lane * 4u;
                        const std::uint32_t stride_waves = kMaxSplits * 8u;
                        float local_hi = -1e30f;
                        std::uint32_t local_pass = 0u;

                        for (std::uint32_t fi = local_b * 8u + wave; fi < far_cnt; fi += stride_waves) {
                            const std::uint32_t lp = sink_p + fi;
                            const std::uint32_t phys = table[lp];
                            float max_margin = -1e30f;
                            if (phys < a.sparse_kv_num_pages) {
                                const std::size_t h_idx =
                                    (static_cast<std::size_t>(l.global_layer_index) * a.sparse_kv_num_pages + phys) *
                                        kKvHeads +
                                    kvh;
                                const std::size_t k_off = h_idx * kHeadDim + d0;
                                const float rad_term = kSqrt128 * a.sparse_k_radius[h_idx];
                                float km[4];
                                #pragma unroll
                                for (std::uint32_t e = 0u; e < 4u; ++e) {
                                    km[e] = load_bf16(a.sparse_k_centroid, k_off + e);
                                }
                                for (std::uint32_t g = 0u; g < kQPerKv; ++g) {
                                    float dot = 0.0f;
                                    #pragma unroll
                                    for (std::uint32_t e = 0u; e < 4u; ++e) {
                                        dot += load_bf16(&smem.ctrl.q[g][0], d0 + e) * km[e];
                                    }
                                    const float upper_log2 = (device::wave32_sum(dot) + rad_term) * scale_log2;
                                    max_margin = fmaxf(max_margin, upper_log2 - smem.ctrl.lse[g]);
                                }
                            }
                            if (lane == 0u) {
                                w.ctrl_scores[kvh][fi] = max_margin;
                                local_hi = fmaxf(local_hi, max_margin);
                                if (max_margin >= floor_margin) ++local_pass;
                            }
                        }
                        if (lane == 0u) {
                            smem.ctrl.red_f[wave] = local_hi;
                            smem.ctrl.red_u[wave] = local_pass;
                        }
                        __syncthreads();
                        if (t == 0u) {
                            float cta_hi = -1e30f;
                            std::uint32_t cta_pass = 0u;
                            for (std::uint32_t wv = 0u; wv < 8u; ++wv) {
                                cta_hi = fmaxf(cta_hi, smem.ctrl.red_f[wv]);
                                cta_pass += smem.ctrl.red_u[wv];
                            }
                            if (cta_pass > 0u) atomicAdd(&w.ctrl_pass[kvh], cta_pass);
                            if (cta_hi > -1e29f) {
                                int* hi_int = reinterpret_cast<int*>(&w.ctrl_hi[kvh]);
                                int cur = __scoped_atomic_load_n(hi_int, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                                while (__int_as_float(cur) < cta_hi) {
                                    const int desired = __float_as_int(cta_hi);
                                    if (__scoped_atomic_compare_exchange_n(
                                            hi_int, &cur, desired, true, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED,
                                            __MEMORY_SCOPE_DEVICE)) {
                                        break;
                                    }
                                }
                            }
                        }
                        grid_barrier(w, ++epoch);

                        if (local_b == 0u) {
                            float lo_t = floor_margin;
                            float hi_t = fmaxf(w.ctrl_hi[kvh], floor_margin);
                            const std::uint32_t total_pass = w.ctrl_pass[kvh];
                            if (t == 0u) smem.ctrl.tau = floor_margin;
                            __syncthreads();

                            if (total_pass > ring_cap_eff) {
                                for (std::uint32_t it = 0u; it < 16u; ++it) {
                                    const float mid = 0.5f * (lo_t + hi_t);
                                    std::uint32_t cnt = 0u;
                                    for (std::uint32_t fi = t; fi < far_cnt; fi += kThreads) {
                                        if (w.ctrl_scores[kvh][fi] >= mid) ++cnt;
                                    }
                                    const std::uint32_t wcnt = static_cast<std::uint32_t>(device::wave32_sum(static_cast<float>(cnt)));
                                    if (lane == 0u) smem.ctrl.red_u[wave] = wcnt;
                                    __syncthreads();
                                    if (t == 0u) {
                                        std::uint32_t tot = 0u;
                                        for (std::uint32_t wv = 0u; wv < 8u; ++wv) tot += smem.ctrl.red_u[wv];
                                        smem.ctrl.red_u[0] = tot;
                                    }
                                    __syncthreads();
                                    if (smem.ctrl.red_u[0] > ring_cap_eff) {
                                        lo_t = mid;
                                    } else {
                                        hi_t = mid;
                                    }
                                }
                                if (t == 0u) smem.ctrl.tau = hi_t;
                                __syncthreads();
                            }

                            const float tau = smem.ctrl.tau;
                            float rej_local = -1e30f;
                            for (std::uint32_t fi = t; fi < far_cnt; fi += kThreads) {
                                const float sc = w.ctrl_scores[kvh][fi];
                                if (sc >= tau) {
                                    const std::uint32_t idx = atomicAdd(&w.ring_tail[kvh], 1u);
                                    if (idx < ring_cap_eff) {
                                        w.ring_pages[kvh][idx] = sink_p + fi;
                                    } else {
                                        rej_local = fmaxf(rej_local, sc);
                                    }
                                } else {
                                    rej_local = fmaxf(rej_local, sc);
                                }
                            }
                            const float rej_w = device::wave32_max(rej_local);
                            if (lane == 0u) smem.ctrl.red_f[wave] = rej_w;
                            __syncthreads();
                            if (t == 0u) {
                                if (w.ring_tail[kvh] > ring_cap_eff) w.ring_tail[kvh] = ring_cap_eff;
                                if (a.sparse_risk_enable != 0u) {
                                    float rej_max = -1e30f;
                                    for (std::uint32_t wv = 0u; wv < 8u; ++wv) rej_max = fmaxf(rej_max, smem.ctrl.red_f[wv]);
                                    if (rej_max > -1e29f) {
                                        const float risk = device::fast_exp2_f32(fminf(rej_max, 20.0f));
                                        atomicMax(reinterpret_cast<int*>(&w.tail_risk_max), __float_as_int(fmaxf(risk, 0.0f)));
                                    }
                                }
                            }
                        }
                        grid_barrier(w, ++epoch);
                    }

                    const std::uint32_t picked = min(w.ring_tail[kvh], ring_cap_eff);
                    for (std::uint32_t idx = split; idx < picked; idx += kMaxSplits) {
                        const std::uint32_t lp = w.ring_pages[kvh][idx];
                        const std::uint32_t phys = table[lp];
                        if (phys >= max_pages) {
                            if (t == 0u) atomicOr(a.error_word, 1u);
                            break;
                        }
                        attend_page_16q<kIsRotG4, kKBits>(
                            a, layer, phys, lp * kPageTokens, min_pos, vis_tokens, kvh, a.sm_scale,
                            qr0, qr1, acc0, m0, l0, acc1, m1, l1, smem.attn.k_lds, smem.attn.v_lds);
                    }
                } else {
                    for (std::uint32_t pi = split; pi < vis_pages_span; pi += kMaxSplits) {
                        const std::uint32_t lp = first_page + pi;
                        const std::uint32_t phys = table[lp];
                        if (phys >= max_pages) {
                            if (t == 0u) atomicOr(a.error_word, 1u);
                            break;
                        }
                        attend_page_16q<kIsRotG4, kKBits>(
                            a, layer, phys, lp * kPageTokens, min_pos, vis_tokens, kvh, a.sm_scale,
                            qr0, qr1, acc0, m0, l0, acc1, m1, l1, smem.attn.k_lds, smem.attn.v_lds);
                    }
                }

                {
                    const std::uint32_t d0 = lane * 4u;
                    *reinterpret_cast<float4*>(&w.attn_out_part[qh0][split][d0]) =
                        make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
                    *reinterpret_cast<float4*>(&w.attn_out_part[qh1][split][d0]) =
                        make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
                    if (lane == 0u) {
                        w.attn_m_part[qh0][split] = m0;
                        w.attn_l_part[qh0][split] = l0;
                        w.attn_m_part[qh1][split] = m1;
                        w.attn_l_part[qh1][split] = l1;
                    }
                }
                grid_barrier(w, ++epoch);

                if (b < kQHeads) {
                    const std::uint32_t qh = b;
                    const std::uint32_t d0 = lane * 4u;
                    const std::uint32_t s_beg = wave * 6u;
                    float m_loc = -1e30f;
                    for (std::uint32_t s = s_beg; s < s_beg + 6u; ++s) {
                        m_loc = fmaxf(m_loc, w.attn_m_part[qh][s]);
                    }
                    float l_loc = 0.0f;
                    float o_loc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (std::uint32_t s = s_beg; s < s_beg + 6u; ++s) {
                        const float ms = w.attn_m_part[qh][s];
                        const float ls = w.attn_l_part[qh][s];
                        if (ls > 0.0f && ms > -1e29f) {
                            const float sc = (ms == m_loc) ? 1.0f : device::fast_exp2_f32(ms - m_loc);
                            l_loc += ls * sc;
                            const float4 pv4 = *reinterpret_cast<const float4*>(&w.attn_out_part[qh][s][d0]);
                            o_loc[0] += pv4.x * sc;
                            o_loc[1] += pv4.y * sc;
                            o_loc[2] += pv4.z * sc;
                            o_loc[3] += pv4.w * sc;
                        }
                    }
                    *reinterpret_cast<float4*>(&smem.red.out[wave][d0]) =
                        make_float4(o_loc[0], o_loc[1], o_loc[2], o_loc[3]);
                    if (lane == 0u) {
                        smem.red.m[wave] = m_loc;
                        smem.red.l[wave] = l_loc;
                    }
                    __syncthreads();
                    if (wave == 0u) {
                        float m_max = -1e30f;
                        for (std::uint32_t wv = 0u; wv < 8u; ++wv) m_max = fmaxf(m_max, smem.red.m[wv]);
                        float sum_l = 0.0f;
                        float out_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (std::uint32_t wv = 0u; wv < 8u; ++wv) {
                            const float ms = smem.red.m[wv];
                            const float ls = smem.red.l[wv];
                            if (ls > 0.0f && ms > -1e29f) {
                                const float sc = (ms == m_max) ? 1.0f : device::fast_exp2_f32(ms - m_max);
                                sum_l += ls * sc;
                                const float4 ov4 = *reinterpret_cast<const float4*>(&smem.red.out[wv][d0]);
                                out_v[0] += ov4.x * sc;
                                out_v[1] += ov4.y * sc;
                                out_v[2] += ov4.z * sc;
                                out_v[3] += ov4.w * sc;
                            }
                        }
                        const float inv_l = sum_l > 0.0f ? (1.0f / sum_l) : 0.0f;
                        #pragma unroll
                        for (std::uint32_t e = 0u; e < 4u; ++e) out_v[e] *= inv_l;
                        if constexpr (kIsRotG4) {
                            shelf::kernel::detail::rotg4::wht128_warp(out_v, lane);
                            #pragma unroll
                            for (std::uint32_t e = 0u; e < 4u; ++e) {
                                out_v[e] *= shelf::kernel::detail::rotg4::sign_of(
                                    d0 + e, shelf::kernel::detail::rotg4::kSaltVO);
                            }
                        }
                        #pragma unroll
                        for (std::uint32_t e = 0u; e < 4u; ++e) {
                            const std::uint32_t idx = qh * kHeadDim + d0 + e;
                            const float gv = load_bf16(w.attn_gate, idx);
                            const float sig = 1.0f / (1.0f + __expf(-gv));
                            w.gated_ctx[idx] = to_bf16(out_v[e] * sig);
                        }
                    }
                }
                grid_barrier(w, ++epoch);
            } else if (stage == 1u) {
                const auto po = make_proj(l, kMuseO);
                if (gwave < kHidden / 128u) {
                    rotate_out_group(po, w.accum, w.norm, gwave);
                }
                grid_barrier(w, ++epoch);
                if (b == 0u) {
                    rmsnorm_oneplus_hidden(w.norm, l.post_attention_layernorm, w.ar, a.post_norm_eps, smem.rot.shared, w.hidden);
                    rmsnorm_oneplus_hidden(w.ar, l.pre_feedforward_layernorm, w.norm, a.rms_norm_eps, smem.rot.shared);
                }
                grid_barrier(w, ++epoch);
            } else if (stage == 2u) {
                const auto pg = make_proj(l, kMuseMlpGate);
                const auto pu = make_proj(l, kMuseMlpUp);
                const std::uint32_t off_u = pg.n * pg.splits;
                constexpr std::uint32_t kMlpGroups = kInter / 128u;
                if (gwave < kMlpGroups) {
                    rotate_out_group(pg, w.accum, w.mlp_gate, gwave);
                } else if (gwave < kMlpGroups * 2u) {
                    rotate_out_group(pu, w.accum + off_u, w.mlp_up, gwave - kMlpGroups);
                }
                grid_barrier(w, ++epoch);
            } else {
                const auto pd = make_proj(l, kMuseMlpDown);
                if (gwave < kHidden / 128u) {
                    rotate_out_group(pd, w.accum, w.norm, gwave);
                }
                grid_barrier(w, ++epoch);
                if (b == 0u) {
                    rmsnorm_oneplus_hidden(w.norm, l.post_feedforward_layernorm, w.hidden, a.post_norm_eps, smem.rot.shared, w.ar);
                }
                grid_barrier(w, ++epoch);
            }
        }
    }

    if (b == 0u) {
        for (std::uint32_t i = t; i < kHidden; i += kThreads) {
            a.output[i] = w.hidden[i];
        }
        if (t == 0u && a.sparse_risk_enable != 0u && a.sparse_tail_risk_out != nullptr) {
            *a.sparse_tail_risk_out = w.tail_risk_max;
        }
    }
}

__global__ void muse_megakernel_reset_sync_kernel(MuseWorkspace* w, MuseGlimmerMegakernelArgs args) {
    w->arrival = 0u;
    w->epoch = 0u;
    w->args = args;
    if (args.error_word != nullptr) *args.error_word = 0u;
}

bool cooperative_launch_ready(int device, const void* fn) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess ||
        !shelf::gpu::is_rdna4_arch_name(prop.gcnArchName)) {
        return false;
    }
    int active_blocks = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, fn, kThreads, 0) != hipSuccess) {
        return false;
    }
    return shelf::gpu::cooperative_grid_fits(prop, active_blocks, kGrid);
}

bool build_layer_descs(
    const DirectModelState& st,
    const runtime::WeightSlot* weights,
    const runtime::StaticParameterSlot* params,
    std::vector<MuseGlimmerLayerDesc>& descs) {
    if (st.layers.empty() || weights == nullptr || params == nullptr) return false;
    descs.resize(st.layers.size());
    for (std::size_t i = 0u; i < st.layers.size(); ++i) {
        const auto& l = st.layers[i];
        auto& d = descs[i];
        const std::uint32_t widx[kMuseProjCount] = {
            l.q_proj, l.k_proj, l.v_proj, l.attn_gate_proj,
            l.o_proj, l.mlp_gate_proj, l.mlp_up_proj, l.mlp_down_proj};
        for (std::uint32_t p = 0u; p < kMuseProjCount; ++p) {
            const auto& ws = weights[widx[p]];
            if (ws.format != quantization::WeightFormat::Exl3Mul24 ||
                ws.payload.exl3.codes == nullptr ||
                ws.payload.exl3.suh == nullptr ||
                ws.payload.exl3.svh == nullptr ||
                ws.payload.exl3.half_rate ||
                ws.payload.exl3.rate_blocks != nullptr ||
                (ws.payload.exl3.ka != 4u && ws.payload.exl3.ka != 5u)) {
                return false;
            }
            d.trellis[p] = static_cast<const std::uint16_t*>(ws.payload.exl3.codes);
            d.suh[p] = static_cast<const std::uint16_t*>(ws.payload.exl3.suh);
            d.svh[p] = static_cast<const std::uint16_t*>(ws.payload.exl3.svh);
            d.bits[p] = ws.payload.exl3.ka;
        }
        d.splits[kMuseQ] = 7u;
        d.splits[kMuseK] = 7u;
        d.splits[kMuseV] = 7u;
        d.splits[kMuseAttnGate] = 7u;
        d.splits[kMuseO] = 5u;
        d.splits[kMuseMlpGate] = 4u;
        d.splits[kMuseMlpUp] = 4u;
        d.splits[kMuseMlpDown] = 9u;
        d.input_layernorm = static_cast<const bf16_t*>(params[l.input_layernorm].device_ptr);
        d.post_attention_layernorm = static_cast<const bf16_t*>(params[l.post_attention_layernorm].device_ptr);
        d.pre_feedforward_layernorm = static_cast<const bf16_t*>(params[l.pre_feedforward_layernorm].device_ptr);
        d.post_feedforward_layernorm = static_cast<const bf16_t*>(params[l.post_feedforward_layernorm].device_ptr);
        if (d.input_layernorm == nullptr || d.post_attention_layernorm == nullptr ||
            d.pre_feedforward_layernorm == nullptr || d.post_feedforward_layernorm == nullptr) {
            return false;
        }
        d.sliding_window = l.sliding_window;
        d.rope_table_index = l.rope_table_index;
        d.apply_rope = l.apply_rope ? 1u : 0u;
        d.global_layer_index = l.global_layer_index;
    }
    return true;
}

}

std::size_t muse_glimmer_megakernel_workspace_bytes() noexcept {
    return sizeof(MuseWorkspace) + 256u;
}

MuseGlimmerMegakernelState::~MuseGlimmerMegakernelState() noexcept {
    (void)shutdown();
}

Status MuseGlimmerMegakernelState::shutdown() noexcept {
    hipError_t first_err = hipSuccess;
    if (d_error_word_ != nullptr) {
        const hipError_t e = hipFree(d_error_word_);
        if (first_err == hipSuccess && e != hipSuccess) first_err = e;
        d_error_word_ = nullptr;
    }
    if (d_layers_ != nullptr) {
        const hipError_t e = hipFree(d_layers_);
        if (first_err == hipSuccess && e != hipSuccess) first_err = e;
        d_layers_ = nullptr;
    }
    layer_count_ = 0u;
    if (first_err != hipSuccess) {
        return Status::hip_error("muse_glimmer megakernel shutdown", hipGetErrorString(first_err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status MuseGlimmerMegakernelState::ensure_initialized(
    const std::vector<MuseGlimmerLayerDesc>& host_layers,
    hipStream_t stream) noexcept {
    if (host_layers.empty()) {
        return Status::invalid_argument("muse_glimmer megakernel: empty layers", __FILE__, __LINE__);
    }
    if (d_layers_ != nullptr && d_error_word_ != nullptr &&
        layer_count_ == static_cast<std::uint32_t>(host_layers.size())) {
        return Status::make_ok();
    }
    (void)shutdown();

    hipError_t err = hipMalloc(reinterpret_cast<void**>(&d_layers_),
                               host_layers.size() * sizeof(MuseGlimmerLayerDesc));
    if (err == hipSuccess) {
        err = hipMalloc(reinterpret_cast<void**>(&d_error_word_), sizeof(std::uint32_t));
    }
    if (err == hipSuccess) {
        if (stream == nullptr) {
            err = hipMemcpy(d_layers_, host_layers.data(),
                            host_layers.size() * sizeof(MuseGlimmerLayerDesc),
                            hipMemcpyHostToDevice);
        } else {
            err = hipMemcpyAsync(d_layers_, host_layers.data(),
                                 host_layers.size() * sizeof(MuseGlimmerLayerDesc),
                                 hipMemcpyHostToDevice, stream);
        }
    }
    if (err != hipSuccess) {
        (void)shutdown();
        return Status::hip_error("muse_glimmer megakernel init", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    layer_count_ = static_cast<std::uint32_t>(host_layers.size());
    return Status::make_ok();
}

bool muse_glimmer_megakernel_env_enabled() noexcept {
    const char* v = std::getenv("SHELF_MUSE_GLIMMER_MEGAKERNEL");
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "ON") == 0 ||
           std::strcmp(v, "on") == 0;
}

Status preinit_muse_glimmer_decode_megakernel(
    const DirectModelState& st,
    const std::vector<runtime::WeightSlot>& weights,
    const std::vector<runtime::StaticParameterSlot>& params) noexcept {
    if (!muse_glimmer_megakernel_env_enabled()) return Status::make_ok();
    if (st.hidden_size != kHidden || st.q_features != kQuery ||
        st.kv_features != kKv || st.intermediate_size != kInter ||
        st.head_dim != kHeadDim || st.layers.empty() || weights.empty() || params.empty()) {
        return Status::make_ok();
    }
    std::vector<MuseGlimmerLayerDesc> descs;
    if (!build_layer_descs(st, weights.data(), params.data(), descs)) {
        return Status::make_ok();
    }
    return st.megakernel_state.ensure_initialized(descs, nullptr);
}

Status try_muse_glimmer_decode_megakernel(
    const DirectModelState& st,
    const bf16_t* input_hidden,
    bf16_t* output_hidden,
    void* scratch_workspace,
    std::size_t scratch_workspace_bytes,
    execution::HostExecutionContext& ctx,
    hipStream_t stream,
    bool& executed) {
    executed = false;
    if (!muse_glimmer_megakernel_env_enabled()) return Status::make_ok();
    if (scratch_workspace == nullptr || scratch_workspace_bytes < sizeof(MuseWorkspace) ||
        ctx.actual_rows != 1u || ctx.num_requests != 1u ||
        ctx.role != runtime::ExecutionRole::Decode ||
        ctx.num_decode_requests != 1u || ctx.num_verify_requests != 0u ||
        ctx.num_prefill_requests != 0u || ctx.mm_embed_count != 0u ||
        ctx.tp_active || ctx.value_trace || ctx.layer_override_count != 0u ||
        ctx.prefix_capture_count != 0u || ctx.mrope_pos_3d != nullptr ||
        ctx.rope_positions != nullptr || ctx.spec.tree_anc_offsets != nullptr ||
        !st.hidden_taps.empty() ||
        st.hidden_size != kHidden || st.q_features != kQuery ||
        st.kv_features != kKv || st.intermediate_size != kInter ||
        st.head_dim != kHeadDim || st.layers.empty() ||
        ctx.weights == nullptr || ctx.host_parameters == nullptr ||
        ctx.row_positions == nullptr || ctx.row_sequence_slots == nullptr ||
        ctx.model_state.block_table.block_tables == nullptr) {
        return Status::make_ok();
    }

    const std::uint32_t kv_dtype = ctx.model_state.kv_dtype;
    const bool is_rotg4 = kv_dtype == static_cast<std::uint32_t>(KVCacheDType::ROTG4);
    const bool is_bf16 = kv_dtype == static_cast<std::uint32_t>(KVCacheDType::BF16);
    if (!is_rotg4 && !is_bf16) return Status::make_ok();
    if (is_rotg4 && (ctx.model_state.kv_rotg4.k_pool == nullptr ||
                     ctx.model_state.kv_rotg4.v_pool == nullptr ||
                     ctx.model_state.kv_rotg4.page_tokens != kPageTokens ||
                     ctx.model_state.kv_rotg4.kv_heads != kKvHeads ||
                     ctx.model_state.kv_rotg4.head_dim != kHeadDim)) {
        return Status::make_ok();
    }
    if (is_bf16 && (ctx.model_state.kv_bf16.k_pool == nullptr ||
                    ctx.model_state.kv_bf16.v_pool == nullptr ||
                    ctx.model_state.kv_bf16.page_tokens != kPageTokens ||
                    ctx.model_state.kv_bf16.kv_heads != kKvHeads ||
                    ctx.model_state.kv_bf16.head_dim != kHeadDim)) {
        return Status::make_ok();
    }

    const void* kernel_fn = nullptr;
    if (is_rotg4) {
        if (ctx.model_state.kv_rotg4.format.k_bits == 5u) {
            kernel_fn = reinterpret_cast<const void*>(muse_glimmer_persistent_decode_kernel<true, 5u>);
        } else if (ctx.model_state.kv_rotg4.format.k_bits == 4u) {
            kernel_fn = reinterpret_cast<const void*>(muse_glimmer_persistent_decode_kernel<true, 4u>);
        } else {
            return Status::make_ok();
        }
    } else {
        kernel_fn = reinterpret_cast<const void*>(muse_glimmer_persistent_decode_kernel<false, 0u>);
    }

    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || !cooperative_launch_ready(device, kernel_fn)) {
        return Status::make_ok();
    }

    if (!st.megakernel_state.initialized()) {
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &cap_st) == hipSuccess &&
            cap_st != hipStreamCaptureStatusNone) {
            return Status::make_ok();
        }
        std::vector<MuseGlimmerLayerDesc> descs;
        if (!build_layer_descs(st, ctx.weights, ctx.host_parameters, descs)) {
            return Status::make_ok();
        }
        Status init_st = st.megakernel_state.ensure_initialized(descs, stream);
        if (!init_st.ok()) return init_st;
    }

    const MuseGlimmerSparseConfig scfg = read_sparse_config_from_env();

    MuseGlimmerMegakernelArgs args{};
    args.workspace = scratch_workspace;
    args.input = input_hidden;
    args.output = output_hidden;
    args.layers = st.megakernel_state.d_layers();
    args.rope_inv_freq = ctx.rope_inv_freq;
    args.rope_table_stride = ctx.rope_table_stride;
    args.positions = ctx.row_positions;
    args.slots = ctx.row_sequence_slots;
    args.table = ctx.model_state.block_table;
    args.kv_rotg4 = ctx.model_state.kv_rotg4;
    args.kv_bf16 = ctx.model_state.kv_bf16;
    args.kv_is_rotg4 = is_rotg4 ? 1u : 0u;
    args.layer_count = st.megakernel_state.layer_count();
    args.rms_norm_eps = st.rms_norm_eps;
    args.post_norm_eps = st.post_norm_eps;
    args.sm_scale = st.sm_scale;
    args.error_word = st.megakernel_state.d_error_word();
    if (st.sparse_state.initialized() && st.sparse_state.use_centroid()) {
        args.sparse_k_centroid = st.sparse_state.k_centroid();
        args.sparse_k_radius = st.sparse_state.k_radius();
        args.sparse_num_global_layers = st.sparse_state.num_global_layers();
        args.sparse_kv_num_pages = st.sparse_state.kv_num_pages();
        args.sparse_decode_enabled = scfg.decode_enabled ? 1u : 0u;
        args.sparse_min_context = scfg.decode_min_context;
        args.sparse_sink_pages = scfg.decode_sink_pages;
        args.sparse_local_pages = scfg.decode_local_pages;
        args.sparse_topk_max_pages = scfg.decode_topk_max_pages;
        args.sparse_topk_auto_scale = scfg.decode_topk_max_explicit ? 0u : 1u;
        args.sparse_top_p_eps = scfg.top_p_eps;
        const char* force_all = std::getenv("SHELF_MUSE_GLIMMER_SPARSE_DECODE_ALL_PAGES");
        args.sparse_force_all_pages =
            (force_all != nullptr && std::strcmp(force_all, "1") == 0) ? 1u : 0u;
    }

    auto* ws_ptr = static_cast<MuseWorkspace*>(args.workspace);
    muse_megakernel_reset_sync_kernel<<<1u, 1u, 0, stream>>>(ws_ptr, args);
    void* kargs[] = {&ws_ptr};
    const hipError_t err = hipLaunchCooperativeKernel(
        kernel_fn,
        dim3(kGrid), dim3(kThreads), kargs, 0, stream);
    if (err != hipSuccess) {
        return Status::hip_error("muse_glimmer_persistent_decode_kernel", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    execution::record_physical_launch(2u);
    execution::record_optimized_op();
    executed = true;
    return Status::make_ok();
}

}
