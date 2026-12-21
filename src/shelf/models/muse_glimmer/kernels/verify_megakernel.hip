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
#include <shelf/models/muse_glimmer/kernels/verify_megakernel.h>
#include <shelf/models/muse_glimmer/model/direct_forward.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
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
constexpr std::uint32_t kMaxSplits = 24u;
constexpr std::uint32_t kRingCap = 2048u;
constexpr std::uint32_t kMaxCtrlPages = 65536u;
constexpr std::uint32_t kAccumFloats = 1048576u;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kSqrt128 = 11.313708498984761f;

constexpr std::uint32_t kProjN[kMuseProjCount] = {
    kQuery, kKv, kKv, kQuery, kHidden, kInter, kInter, kHidden};
constexpr std::uint32_t kProjK[kMuseProjCount] = {
    kHidden, kHidden, kHidden, kHidden, kQuery, kHidden, kHidden, kInter};

struct alignas(256) MuseVerifyWorkspace {
    alignas(128) std::uint32_t arrival;
    alignas(128) std::uint32_t epoch;
    alignas(128) MuseGlimmerVerifyMegakernelArgs args;
    alignas(128) std::uint32_t ring_tail[kKvHeads];
    alignas(128) std::uint32_t ctrl_pass[kKvHeads];
    alignas(128) float ctrl_hi[kKvHeads];
    alignas(128) float base_lse[kKvHeads][kQPerKv];
    alignas(16) std::uint32_t ring_pages[kKvHeads][kRingCap];
    alignas(16) float ctrl_scores[kKvHeads][kMaxCtrlPages];
    alignas(16) bf16_t hidden[kMuseVerifyMaxRows][kHidden];
    alignas(16) bf16_t norm[kMuseVerifyMaxRows][kHidden];
    alignas(16) bf16_t ar[kMuseVerifyMaxRows][kHidden];
    alignas(16) bf16_t q[kMuseVerifyMaxRows][kQuery];
    alignas(16) bf16_t k[kMuseVerifyMaxRows][kKv];
    alignas(16) bf16_t v[kMuseVerifyMaxRows][kKv];
    alignas(16) bf16_t attn_gate[kMuseVerifyMaxRows][kQuery];
    alignas(16) bf16_t q_ready[kMuseVerifyMaxRows][kQuery];
    alignas(16) float q_rot[kMuseVerifyMaxRows][kQuery];
    alignas(16) bf16_t k_ready[kMuseVerifyMaxRows][kKv];
    alignas(16) bf16_t gated_ctx[kMuseVerifyMaxRows][kQuery];
    alignas(16) bf16_t mlp_gate[kMuseVerifyMaxRows][kInter];
    alignas(16) bf16_t mlp_up[kMuseVerifyMaxRows][kInter];
    alignas(16) std::int8_t codes[4][kInter / 128u][kMuseVerifyMaxRows][128u];
    alignas(16) float scales[4][kInter / 128u][kMuseVerifyMaxRows];
    alignas(16) float accum[kAccumFloats];
    alignas(16) float attn_out_part[kMuseVerifyMaxRows][kQHeads][kMaxSplits][kHeadDim];
    alignas(16) float attn_m_part[kMuseVerifyMaxRows][kQHeads][kMaxSplits];
    alignas(16) float attn_l_part[kMuseVerifyMaxRows][kQHeads][kMaxSplits];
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

__device__ __forceinline__ void grid_barrier(MuseVerifyWorkspace& w, std::uint32_t epoch) {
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

struct VerifyProjection {
    const std::uint16_t* trellis;
    const std::uint16_t* suh;
    const std::uint16_t* svh;
    std::uint32_t k;
    std::uint32_t n;
    std::uint32_t bits;
    std::uint32_t splits;
};

__device__ __forceinline__ VerifyProjection make_proj(
    const MuseGlimmerLayerDesc& l, std::uint32_t p) {
    return {l.trellis[p], l.suh[p], l.svh[p],
            kProjK[p], kProjN[p], l.bits[p], l.splits[p]};
}

__device__ __forceinline__ float inverse_rms_hidden(
    const bf16_t* in, float eps, float* partial) {
    const std::uint32_t t = threadIdx.x;
    const auto* in4 = reinterpret_cast<const uint4*>(in);
    float sum = 0.0f;
    for (std::uint32_t i = t; i < kHidden / 8u; i += kThreads) {
        const uint4 v = in4[i];
        const std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (std::uint32_t j = 0u; j < 4u; ++j) {
            const float a = bf16_to_f32(bf16_t{static_cast<std::uint16_t>(w[j] & 0xFFFFu)});
            const float b = bf16_to_f32(bf16_t{static_cast<std::uint16_t>(w[j] >> 16u)});
            sum += a * a + b * b;
        }
    }
    const float wsum = device::wave32_sum(sum);
    if ((t & 31u) == 0u) partial[t >> 5u] = wsum;
    __syncthreads();
    if (t == 0u) {
        float s = 0.0f;
        for (std::uint32_t k = 0u; k < 8u; ++k) s += partial[k];
        partial[0] = rsqrtf(s / static_cast<float>(kHidden) + eps);
    }
    __syncthreads();
    return partial[0];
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
    const VerifyProjection& p, const bf16_t* in, const bf16_t* up,
    std::int8_t (&codes)[kInter / 128u][kMuseVerifyMaxRows][128u],
    float (&scales)[kInter / 128u][kMuseVerifyMaxRows],
    std::uint32_t m, std::uint32_t g, float* shared, float* peaks) {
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
        codes[group][m][t] = static_cast<std::int8_t>(static_cast<std::int32_t>(q));
        if (t == 0u) scales[group][m] = scale;
    }
    __syncthreads();
}

__device__ __forceinline__ void run_gemm_wmma_wave_packed(
    const VerifyProjection& p,
    const std::int8_t* codes_packed,
    const float* scales_packed,
    float* tmp,
    std::uint32_t rows,
    std::uint32_t task,
    std::uint32_t lane) {
    const std::uint32_t n_tiles = p.n >> 4u;
    const std::uint32_t split = task / n_tiles;
    const std::uint32_t nt = task - split * n_tiles;
    const std::uint32_t k_groups = p.k >> 7u;
    const std::uint32_t per_split = (k_groups + p.splits - 1u) / p.splits;
    const std::uint32_t kc0 = split * per_split;
    const std::uint32_t kc1 = min(k_groups, kc0 + per_split);
    const auto* trellis = vector_live(reinterpret_cast<const std::uint32_t*>(p.trellis));
    const std::int8_t* vcodes = vector_live(codes_packed);
    const float* vscales = vector_live(scales_packed);
    float* y_split = vector_live(tmp + static_cast<std::size_t>(split) * rows * p.n);
    if (p.bits == 4u) {
        detail::exl3_wmma_wave_m8_packed<4u>(
            trellis, vcodes, vscales, y_split, p.n, nt * 16u, rows, p.k, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m8_packed<5u>(
            trellis, vcodes, vscales, y_split, p.n, nt * 16u, rows, p.k, nt, kc0, kc1, lane);
    }
}

__device__ __forceinline__ void rotate_out_group_row(
    const VerifyProjection& p, const float* tmp, std::uint32_t rows, std::uint32_t m,
    bf16_t* out, std::uint32_t group) {
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t col = group * 128u + lane * 4u;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    const std::size_t split_stride = static_cast<std::size_t>(rows) * p.n;
    const std::size_t row_off = static_cast<std::size_t>(m) * p.n + col;
    for (std::uint32_t split = 0u; split < p.splits; ++split) {
        const float4 y = *reinterpret_cast<const float4*>(tmp + static_cast<std::size_t>(split) * split_stride + row_off);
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

    const std::uint32_t vphys = vector_live(phys);
    const std::uint32_t vlayer = vector_live(layer);
    const std::uint32_t sid =
        (kv.format.sink_tokens > 0u && pos < kv.format.sink_tokens &&
         kv.page_sink_ids != nullptr && kv.sink_slots > 0u &&
         page_off < kv.sink_slot_tokens)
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
            static_cast<std::uint64_t>(page_off) * sink_elems_tok +
            static_cast<std::uint64_t>(kvh) * kHeadDim + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            kv.k_sink_pool[soff + e] = __half_as_ushort(__float2half(kx[e]));
            kv.v_sink_pool[soff + e] = __half_as_ushort(__float2half(vx[e]));
        }
    }

    const std::uint32_t vram_pages = kv.vram_num_pages != 0u ? kv.vram_num_pages : kv.num_pages;
    const bool is_host = (kv.k_host_pool != nullptr && kv.v_host_pool != nullptr && vphys >= vram_pages);
    const std::uint32_t local_page = is_host ? (vphys - vram_pages) : vphys;
    const std::uint32_t stride_pages = is_host ? kv.host_num_pages : vram_pages;
    const std::uint64_t vecs_per_layer =
        static_cast<std::uint64_t>(stride_pages) * kPageTokens * kKvHeads;
    const std::uint64_t vec =
        static_cast<std::uint64_t>(vlayer) * vecs_per_layer +
        (static_cast<std::uint64_t>(local_page) * kPageTokens + page_off) * kKvHeads + kvh;
    constexpr std::uint32_t kKSlotBytes = (kKBits == 5u) ? 88u : 72u;
    constexpr std::uint32_t kVSlotBytes = 72u;
    std::uint8_t* k_dst = (is_host ? kv.k_host_pool : kv.k_pool) + vec * kKSlotBytes;
    std::uint8_t* v_dst = (is_host ? kv.v_host_pool : kv.v_pool) + vec * kVSlotBytes;

    encode_rotg4_128_warp<kKBits>(kx, lane, k_dst);
    encode_rotg4_128_warp<4u>(vx, lane, v_dst);
}

__device__ __forceinline__ void update_centroid_inline_warp(
    const MuseGlimmerVerifyMegakernelArgs& a, std::uint32_t global_layer_idx,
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
__device__ __forceinline__ void attend_page_verify(
    const MuseGlimmerVerifyMegakernelArgs& a,
    MuseVerifyWorkspace& w,
    std::uint32_t layer, std::uint32_t phys,
    std::uint32_t page_start, std::uint32_t min_pos_any, std::uint32_t max_vis_any,
    const std::uint32_t* row_min_pos,
    const std::uint32_t* row_vis,
    std::uint32_t active_m, std::uint32_t kvh, std::uint32_t qh, std::uint32_t split, float sm_scale,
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
        if (p_ld >= min_pos_any && p_ld < max_vis_any) {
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

        for (std::uint32_t m = 0u; m < active_m; ++m) {
            const std::uint32_t rmin = row_min_pos[m];
            const std::uint32_t rvis = row_vis[m];
            const std::uint32_t h_start = page_start + half * 8u;
            if (h_start >= rvis || h_start + 8u <= rmin) continue;
            const float4 qf = *reinterpret_cast<const float4*>(&w.q_rot[m][qh * kHeadDim + d0]);
            float4 acc4 = *reinterpret_cast<const float4*>(&w.attn_out_part[m][qh][split][d0]);
            float mv = w.attn_m_part[m][qh][split];
            float lv = w.attn_l_part[m][qh][split];
            for (std::uint32_t sub = 0u; sub < 8u; ++sub) {
                const std::uint32_t p = h_start + sub;
                if (p < rmin || p >= rvis) continue;
                const float4 kf = *reinterpret_cast<const float4*>(&k_lds[sub][d0]);
                const float4 vf = *reinterpret_cast<const float4*>(&v_lds[sub][d0]);
                const float dot = qf.x * kf.x + qf.y * kf.y + qf.z * kf.z + qf.w * kf.w;
                const float s = device::wave32_sum(dot) * scale_log2;
                const float m_new = fmaxf(mv, s);
                const float al = (mv > -1e29f)
                    ? ((m_new == mv) ? 1.0f : device::fast_exp2_f32(mv - m_new))
                    : 0.0f;
                const float wt = device::fast_exp2_f32(s - m_new);
                lv = lv * al + wt;
                mv = m_new;
                acc4.x = acc4.x * al + wt * vf.x;
                acc4.y = acc4.y * al + wt * vf.y;
                acc4.z = acc4.z * al + wt * vf.z;
                acc4.w = acc4.w * al + wt * vf.w;
            }
            *reinterpret_cast<float4*>(&w.attn_out_part[m][qh][split][d0]) = acc4;
            if (lane == 0u) {
                w.attn_m_part[m][qh][split] = mv;
                w.attn_l_part[m][qh][split] = lv;
            }
        }
        __syncthreads();
    }
}

template <bool kIsRotG4, std::uint32_t kKBits>
__global__ __launch_bounds__(kThreads, 3)
void muse_glimmer_persistent_verify_kernel(MuseVerifyWorkspace* ws_ptr) {
    __shared__ alignas(16) std::uint8_t s_args_buf[sizeof(MuseGlimmerVerifyMegakernelArgs)];
    __shared__ MuseGlimmerLayerDesc s_ld;
    __shared__ struct {
        const std::uint32_t* table;
        std::uint32_t pos[kMuseVerifyMaxRows];
        std::uint32_t phys[kMuseVerifyMaxRows];
        std::uint32_t row_min_pos[kMuseVerifyMaxRows];
        std::uint32_t row_vis[kMuseVerifyMaxRows];
        std::uint32_t rows;
        std::uint32_t max_pages;
        std::uint32_t max_vis_tokens;
        std::uint32_t total_vis_pages;
        std::uint32_t min_pos_any;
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
            float lse[16];
            float red_f[8];
            std::uint32_t red_u[8];
            float tau;
        } ctrl;
        float epi[kMuseVerifyMaxRows * 128u];
    } smem;

    const std::uint32_t t = threadIdx.x;
    const std::uint32_t b = vector_live(blockIdx.x);
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;
    const std::uint32_t gwave = b * 8u + wave;

    {
        const auto* src_u32 = reinterpret_cast<const std::uint32_t*>(&ws_ptr->args);
        auto* dst_u32 = reinterpret_cast<std::uint32_t*>(s_args_buf);
        constexpr std::uint32_t kArgsWords = sizeof(MuseGlimmerVerifyMegakernelArgs) / sizeof(std::uint32_t);
        for (std::uint32_t i = t; i < kArgsWords; i += kThreads) {
            dst_u32[i] = src_u32[i];
        }
    }
    __syncthreads();
    if (t == 0u) {
        const auto& a0 = *reinterpret_cast<const MuseGlimmerVerifyMegakernelArgs*>(s_args_buf);
        const std::uint32_t rows0 = a0.rows;
        const std::uint32_t max_p0 = kIsRotG4 ? a0.kv_rotg4.num_pages : a0.kv_bf16.num_pages;
        const std::uint32_t slot0 = a0.slots[0];
        std::uint32_t ok0 = (rows0 >= 1u && rows0 <= kMuseVerifyMaxRows && slot0 < a0.table.max_sequences) ? 1u : 0u;
        const std::uint32_t* tbl0 =
            (ok0 != 0u) ? (a0.table.block_tables + static_cast<std::size_t>(slot0) * a0.table.block_table_stride)
                        : nullptr;
        std::uint32_t max_pos = 0u;
        for (std::uint32_t m = 0u; m < kMuseVerifyMaxRows; ++m) {
            if (m < rows0 && ok0 != 0u) {
                if (a0.slots[m] != slot0) {
                    ok0 = 0u;
                    break;
                }
                const std::uint32_t pm = a0.positions[m];
                const std::uint32_t lp = pm / kPageTokens;
                if (lp >= a0.table.block_table_stride) {
                    ok0 = 0u;
                    break;
                }
                const std::uint32_t ph = tbl0[lp];
                if (ph >= max_p0) {
                    ok0 = 0u;
                    break;
                }
                s_ctx.pos[m] = pm;
                s_ctx.phys[m] = ph;
                if (pm > max_pos) max_pos = pm;
            } else {
                s_ctx.pos[m] = 0u;
                s_ctx.phys[m] = 0u;
            }
        }
        s_ctx.table = tbl0;
        s_ctx.rows = rows0;
        s_ctx.max_pages = max_p0;
        s_ctx.max_vis_tokens = max_pos + 1u;
        s_ctx.total_vis_pages = (max_pos + kPageTokens) / kPageTokens;
        s_ctx.valid = ok0;
        if (ok0 == 0u && b == 0u) atomicOr(a0.error_word, 1u);
    }
    __syncthreads();
    if (s_ctx.valid == 0u) return;

    const MuseGlimmerVerifyMegakernelArgs& a =
        *vector_live(reinterpret_cast<const MuseGlimmerVerifyMegakernelArgs*>(s_args_buf));
    auto& w = *vector_live(ws_ptr);
    const std::uint32_t rows = vector_live(s_ctx.rows);

    std::uint32_t epoch = vector_live(0u);
    if (b < rows) {
        const bf16_t* src_row = a.input + static_cast<std::size_t>(b) * kHidden;
        for (std::uint32_t i = t; i < kHidden; i += kThreads) {
            w.hidden[b][i] = src_row[i];
        }
    }
    grid_barrier(w, ++epoch);

    for (std::uint32_t layer = 0u; layer < a.layer_count; ++layer) {
        if (t == 0u) s_ld = a.layers[layer];
        __syncthreads();
        const MuseGlimmerLayerDesc& l = *vector_live(&s_ld);
        const std::uint32_t vlayer = vector_live(layer);
        const std::uint32_t max_pages = vector_live(s_ctx.max_pages);
        const std::uint32_t max_vis_tokens = vector_live(s_ctx.max_vis_tokens);
        const std::uint32_t total_vis_pages = vector_live(s_ctx.total_vis_pages);
        const std::uint32_t* table = vector_live(s_ctx.table);

        if (b < rows) {
            rmsnorm_oneplus_hidden(w.hidden[b], l.input_layernorm, w.norm[b], a.rms_norm_eps, smem.rot.shared);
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
            const std::uint32_t tasks_per_row = groups_per_proj * count;
            const std::uint32_t total_rot_tasks = tasks_per_row * rows;
            for (std::uint32_t rt = b; rt < total_rot_tasks; rt += kGrid) {
                const std::uint32_t m = rt / tasks_per_row;
                const std::uint32_t rem = rt - m * tasks_per_row;
                const std::uint32_t p = rem / groups_per_proj;
                const std::uint32_t grp2 = rem - p * groups_per_proj;
                const bf16_t* x = (stage == 1u) ? w.gated_ctx[m] :
                                  (stage == 3u) ? w.mlp_gate[m] : w.norm[m];
                const bf16_t* up = (stage == 3u) ? w.mlp_up[m] : nullptr;
                rotate_in_2g(make_proj(l, first + p), x, up,
                             w.codes[p], w.scales[p], m, grp2 * 2u,
                             smem.rot.shared, smem.rot.peaks);
            }
            grid_barrier(w, ++epoch);

            std::uint32_t task_base = vector_live(0u);
            std::uint32_t accum_base = vector_live(0u);
#pragma nounroll
            for (std::uint32_t p = 0u; p < count; ++p) {
                const auto pr = make_proj(l, first + p);
                const std::uint32_t tasks = (pr.n >> 4u) * pr.splits;
                const std::uint32_t end = task_base + tasks;
                const std::uint32_t first_round = (task_base / kTotalWaves) * kTotalWaves;
                for (std::uint32_t wt = first_round + gwave; wt < end; wt += kTotalWaves) {
                    if (wt >= task_base) {
                        run_gemm_wmma_wave_packed(
                            pr, &w.codes[p][0][0][0], &w.scales[p][0][0],
                            w.accum + accum_base, rows, wt - task_base, lane);
                    }
                }
                task_base = vector_live(end);
                accum_base = vector_live(accum_base + rows * pr.n * pr.splits);
            }
            grid_barrier(w, ++epoch);

            if (stage == 0u) {
                const auto pq = make_proj(l, kMuseQ);
                const auto pk = make_proj(l, kMuseK);
                const auto pv = make_proj(l, kMuseV);
                const auto pg = make_proj(l, kMuseAttnGate);
                const std::uint32_t off_k = rows * pq.n * pq.splits;
                const std::uint32_t off_v = off_k + rows * pk.n * pk.splits;
                const std::uint32_t off_g = off_v + rows * pv.n * pv.splits;
                const std::uint32_t total_out = rows * 68u;
                for (std::uint32_t ow = gwave; ow < total_out; ow += kTotalWaves) {
                    const std::uint32_t m = ow / 68u;
                    const std::uint32_t u = ow - m * 68u;
                    if (u < 32u) {
                        rotate_out_group_row(pq, w.accum, rows, m, w.q[m], u);
                    } else if (u < 64u) {
                        rotate_out_group_row(pg, w.accum + off_g, rows, m, w.attn_gate[m], u - 32u);
                    } else if (u < 66u) {
                        rotate_out_group_row(pk, w.accum + off_k, rows, m, w.k[m], u - 64u);
                    } else {
                        rotate_out_group_row(pv, w.accum + off_v, rows, m, w.v[m], u - 66u);
                    }
                }
                grid_barrier(w, ++epoch);

                const double* rope_inv =
                    (l.apply_rope != 0u && a.rope_inv_freq != nullptr)
                        ? (a.rope_inv_freq + static_cast<std::size_t>(l.rope_table_index) * a.rope_table_stride)
                        : nullptr;
                const std::uint32_t q_tasks = rows * kQHeads;
                const std::uint32_t kv_tasks = rows * kKvHeads;
                if (gwave < q_tasks) {
                    const std::uint32_t m = gwave / kQHeads;
                    const std::uint32_t qh = gwave - m * kQHeads;
                    weightless_norm_rope_head_warp(
                        w.q[m] + qh * kHeadDim, w.q_ready[m] + qh * kHeadDim,
                        a.rms_norm_eps, l.apply_rope != 0u, rope_inv, s_ctx.pos[m]);
                    const std::uint32_t d0 = lane * 4u;
                    float qr[4];
                    if constexpr (kIsRotG4) {
                        #pragma unroll
                        for (std::uint32_t e = 0u; e < 4u; ++e) {
                            qr[e] = load_bf16(w.q_ready[m], qh * kHeadDim + d0 + e) *
                                    shelf::kernel::detail::rotg4::sign_of(
                                        d0 + e, shelf::kernel::detail::rotg4::kSaltKQ);
                        }
                        shelf::kernel::detail::rotg4::wht128_warp(qr, lane);
                    } else {
                        #pragma unroll
                        for (std::uint32_t e = 0u; e < 4u; ++e) {
                            qr[e] = load_bf16(w.q_ready[m], qh * kHeadDim + d0 + e);
                        }
                    }
                    *reinterpret_cast<float4*>(&w.q_rot[m][qh * kHeadDim + d0]) =
                        make_float4(qr[0], qr[1], qr[2], qr[3]);
                } else if (gwave < q_tasks + kv_tasks) {
                    const std::uint32_t idx = gwave - q_tasks;
                    const std::uint32_t m = idx / kKvHeads;
                    const std::uint32_t kvh = idx - m * kKvHeads;
                    const std::uint32_t pm = s_ctx.pos[m];
                    const std::uint32_t ph = s_ctx.phys[m];
                    weightless_norm_rope_head_warp(
                        w.k[m] + kvh * kHeadDim, w.k_ready[m] + kvh * kHeadDim,
                        a.rms_norm_eps, l.apply_rope != 0u, rope_inv, pm);
                    if constexpr (kIsRotG4) {
                        kv_append_rotg4_warp<kKBits>(a.kv_rotg4, vlayer, ph, pm, kvh,
                                                     w.k_ready[m] + kvh * kHeadDim,
                                                     w.v[m] + kvh * kHeadDim);
                    } else {
                        const std::uint32_t page_off = pm % kPageTokens;
                        const std::uint64_t base =
                            static_cast<std::uint64_t>(vlayer) * a.kv_bf16.elems_per_layer +
                            static_cast<std::uint64_t>(ph) * a.kv_bf16.elems_per_page +
                            static_cast<std::uint64_t>(page_off) * a.kv_bf16.elems_per_token +
                            static_cast<std::uint64_t>(kvh) * kHeadDim + lane * 4u;
                        #pragma unroll
                        for (std::uint32_t e = 0u; e < 4u; ++e) {
                            a.kv_bf16.k_pool[base + e] = w.k_ready[m][kvh * kHeadDim + lane * 4u + e];
                            a.kv_bf16.v_pool[base + e] = w.v[m][kvh * kHeadDim + lane * 4u + e];
                        }
                    }
                } else if (b == (kGrid - 1u) && t == 0u) {
                    for (std::uint32_t kh = 0u; kh < kKvHeads; ++kh) {
                        w.ring_tail[kh] = 0u;
                        w.ctrl_pass[kh] = 0u;
                        w.ctrl_hi[kh] = -1e30f;
                        for (std::uint32_t g = 0u; g < kQPerKv; ++g) w.base_lse[kh][g] = -1e30f;
                    }
                }
                grid_barrier(w, ++epoch);

                if (l.sliding_window == 0u) {
                    if (gwave < kKvHeads) {
                        const std::uint32_t kvh = gwave;
                        for (std::uint32_t m = 0u; m < rows; ++m) {
                            update_centroid_inline_warp(
                                a, l.global_layer_index, s_ctx.phys[m], s_ctx.pos[m], kvh,
                                w.k_ready[m] + kvh * kHeadDim);
                        }
                    }
                    grid_barrier(w, ++epoch);
                }

                if (t == 0u) {
                    std::uint32_t mpa = UINT32_MAX;
                    for (std::uint32_t m = 0u; m < kMuseVerifyMaxRows; ++m) {
                        if (m < rows) {
                            const std::uint32_t vm = s_ctx.pos[m] + 1u;
                            const std::uint32_t mm =
                                (l.sliding_window != 0u && vm > l.sliding_window) ? (vm - l.sliding_window) : 0u;
                            s_ctx.row_vis[m] = vm;
                            s_ctx.row_min_pos[m] = mm;
                            if (mm < mpa) mpa = mm;
                        } else {
                            s_ctx.row_vis[m] = 0u;
                            s_ctx.row_min_pos[m] = UINT32_MAX;
                        }
                    }
                    s_ctx.min_pos_any = (mpa == UINT32_MAX) ? 0u : mpa;
                }
                __syncthreads();
                const std::uint32_t min_pos_any = vector_live(s_ctx.min_pos_any);
                const std::uint32_t first_page = vector_live(min_pos_any / kPageTokens);
                const std::uint32_t vis_pages_span = vector_live(total_vis_pages - first_page);
                const std::uint32_t* row_min_pos = vector_live(s_ctx.row_min_pos);
                const std::uint32_t* row_vis = vector_live(s_ctx.row_vis);

                const std::uint32_t kvh = vector_live(b / 48u);
                const std::uint32_t rem48 = b - kvh * 48u;
                const std::uint32_t q_half = vector_live(rem48 / kMaxSplits);
                const std::uint32_t split = vector_live(rem48 - q_half * kMaxSplits);
                const std::uint32_t qh = kvh * kQPerKv + q_half * 8u + wave;

                {
                    const std::uint32_t d0 = lane * 4u;
                    for (std::uint32_t m = 0u; m < rows; ++m) {
                        *reinterpret_cast<float4*>(&w.attn_out_part[m][qh][split][d0]) =
                            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (lane == 0u) {
                            w.attn_m_part[m][qh][split] = -1e30f;
                            w.attn_l_part[m][qh][split] = 0.0f;
                        }
                    }
                }

                const bool use_sparse =
                    (a.sparse_decode_enabled != 0u) &&
                    (l.sliding_window == 0u) &&
                    (max_vis_tokens > a.sparse_min_context) &&
                    (a.sparse_k_centroid != nullptr) &&
                    (a.sparse_k_radius != nullptr) &&
                    (l.global_layer_index < a.sparse_num_global_layers) &&
                    (total_vis_pages > a.sparse_sink_pages + a.sparse_local_pages + 4u) &&
                    ((total_vis_pages - a.sparse_sink_pages - a.sparse_local_pages) <= kMaxCtrlPages);

                if (use_sparse) {
                    const std::uint32_t sink_p = vector_live(a.sparse_sink_pages);
                    const std::uint32_t local_begin = vector_live(total_vis_pages - a.sparse_local_pages);
                    const std::uint32_t far_cnt = vector_live(local_begin - sink_p);
                    const std::uint32_t scaled_cap =
                        (a.sparse_topk_auto_scale != 0u)
                            ? max(a.sparse_topk_max_pages, far_cnt >> 5u)
                            : a.sparse_topk_max_pages;
                    const std::uint32_t ring_cap_eff = vector_live(min(kRingCap, scaled_cap));
                    const std::uint32_t prot_total = vector_live(sink_p + a.sparse_local_pages);

                    for (std::uint32_t pi = split; pi < prot_total; pi += kMaxSplits) {
                        const std::uint32_t lp = (pi < sink_p) ? pi : (local_begin + (pi - sink_p));
                        const std::uint32_t phys = table[lp];
                        if (phys >= max_pages) {
                            if (t == 0u) atomicOr(a.error_word, 1u);
                            break;
                        }
                        attend_page_verify<kIsRotG4, kKBits>(
                            a, w, vlayer, phys, lp * kPageTokens, min_pos_any, max_vis_tokens,
                            row_min_pos, row_vis, rows, kvh, qh, split, a.sm_scale,
                            smem.attn.k_lds, smem.attn.v_lds);
                    }

                    if (lane == 0u) {
                        const std::uint32_t g_loc = q_half * 8u + wave;
                        float lse_best = -1e30f;
                        for (std::uint32_t m = 0u; m < rows; ++m) {
                            const float mv = w.attn_m_part[m][qh][split];
                            const float lv = w.attn_l_part[m][qh][split];
                            if (lv > 0.0f && mv > -1e29f) {
                                lse_best = fmaxf(lse_best, mv + log2f(lv));
                            }
                        }
                        if (lse_best > -1e29f) {
                            int* lse_int = reinterpret_cast<int*>(&w.base_lse[kvh][g_loc]);
                            int cur = __scoped_atomic_load_n(lse_int, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                            while (__int_as_float(cur) < lse_best) {
                                const int desired = __float_as_int(lse_best);
                                if (__scoped_atomic_compare_exchange_n(
                                        lse_int, &cur, desired, true, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED,
                                        __MEMORY_SCOPE_DEVICE)) {
                                    break;
                                }
                            }
                        }
                    }
                    grid_barrier(w, ++epoch);

                    const float eps = vector_live(fmaxf(a.sparse_top_p_eps, 1e-5f));
                    const float floor_margin = vector_live(-log2f(static_cast<float>(far_cnt) * 16.0f / eps));
                    const float scale_log2 = vector_live(a.sm_scale * kLog2E);
                    const std::uint32_t d0 = lane * 4u;
                    const std::uint32_t local_b48 = vector_live(rem48);
                    const std::uint32_t stride_waves = vector_live(48u * 8u);

                    if (t < kQPerKv) smem.ctrl.lse[t] = w.base_lse[kvh][t];
                    __syncthreads();

                    float local_hi = -1e30f;
                    std::uint32_t local_pass = 0u;
                    for (std::uint32_t fi = local_b48 * 8u + wave; fi < far_cnt; fi += stride_waves) {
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
                            for (std::uint32_t m = 0u; m < rows; ++m) {
                                const bf16_t* qm = w.q_ready[m] + kvh * kQPerKv * kHeadDim;
                                for (std::uint32_t g = 0u; g < kQPerKv; ++g) {
                                    float dot = 0.0f;
                                    #pragma unroll
                                    for (std::uint32_t e = 0u; e < 4u; ++e) {
                                        dot += load_bf16(qm, g * kHeadDim + d0 + e) * km[e];
                                    }
                                    const float upper_log2 = (device::wave32_sum(dot) + rad_term) * scale_log2;
                                    max_margin = fmaxf(max_margin, upper_log2 - smem.ctrl.lse[g]);
                                }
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

                    if (local_b48 == 0u) {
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
                        for (std::uint32_t fi = t; fi < far_cnt; fi += kThreads) {
                            if (w.ctrl_scores[kvh][fi] >= tau) {
                                const std::uint32_t idx = atomicAdd(&w.ring_tail[kvh], 1u);
                                if (idx < ring_cap_eff) w.ring_pages[kvh][idx] = sink_p + fi;
                            }
                        }
                        __syncthreads();
                        if (t == 0u && w.ring_tail[kvh] > ring_cap_eff) w.ring_tail[kvh] = ring_cap_eff;
                    }
                    grid_barrier(w, ++epoch);

                    const std::uint32_t picked = min(w.ring_tail[kvh], ring_cap_eff);
                    for (std::uint32_t idx = split; idx < picked; idx += kMaxSplits) {
                        const std::uint32_t lp = w.ring_pages[kvh][idx];
                        const std::uint32_t phys = table[lp];
                        if (phys >= max_pages) {
                            if (t == 0u) atomicOr(a.error_word, 1u);
                            break;
                        }
                        attend_page_verify<kIsRotG4, kKBits>(
                            a, w, vlayer, phys, lp * kPageTokens, min_pos_any, max_vis_tokens,
                            row_min_pos, row_vis, rows, kvh, qh, split, a.sm_scale,
                            smem.attn.k_lds, smem.attn.v_lds);
                    }
                } else {
                    for (std::uint32_t pi = split; pi < vis_pages_span; pi += kMaxSplits) {
                        const std::uint32_t lp = first_page + pi;
                        const std::uint32_t phys = table[lp];
                        if (phys >= max_pages) {
                            if (t == 0u) atomicOr(a.error_word, 1u);
                            break;
                        }
                        attend_page_verify<kIsRotG4, kKBits>(
                            a, w, vlayer, phys, lp * kPageTokens, min_pos_any, max_vis_tokens,
                            row_min_pos, row_vis, rows, kvh, qh, split, a.sm_scale,
                            smem.attn.k_lds, smem.attn.v_lds);
                    }
                }
                grid_barrier(w, ++epoch);

                const std::uint32_t red_tasks = rows * kQHeads;
                if (gwave < red_tasks) {
                    const std::uint32_t m = gwave / kQHeads;
                    const std::uint32_t qh_r = gwave - m * kQHeads;
                    const std::uint32_t d0 = lane * 4u;
                    float m_max = -1e30f;
                    for (std::uint32_t s = 0u; s < kMaxSplits; ++s) {
                        m_max = fmaxf(m_max, w.attn_m_part[m][qh_r][s]);
                    }
                    float sum_l = 0.0f;
                    float out_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (std::uint32_t s = 0u; s < kMaxSplits; ++s) {
                        const float ms = w.attn_m_part[m][qh_r][s];
                        const float ls = w.attn_l_part[m][qh_r][s];
                        if (ls > 0.0f && ms > -1e29f) {
                            const float sc = (ms == m_max) ? 1.0f : device::fast_exp2_f32(ms - m_max);
                            sum_l += ls * sc;
                            const float4 ov = *reinterpret_cast<const float4*>(&w.attn_out_part[m][qh_r][s][d0]);
                            out_v[0] += ov.x * sc;
                            out_v[1] += ov.y * sc;
                            out_v[2] += ov.z * sc;
                            out_v[3] += ov.w * sc;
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
                        const std::uint32_t idx = qh_r * kHeadDim + d0 + e;
                        const float gv = load_bf16(w.attn_gate[m], idx);
                        const float sig = 1.0f / (1.0f + __expf(-gv));
                        w.gated_ctx[m][idx] = to_bf16(out_v[e] * sig);
                    }
                }
                grid_barrier(w, ++epoch);
            } else if (stage == 1u) {
                const auto po = make_proj(l, kMuseO);
                constexpr std::uint32_t kHG = kHidden / 128u;
                const std::uint32_t total_g = rows * kHG;
                for (std::uint32_t ow = gwave; ow < total_g; ow += kTotalWaves) {
                    const std::uint32_t m = ow / kHG;
                    const std::uint32_t g = ow - m * kHG;
                    rotate_out_group_row(po, w.accum, rows, m, w.norm[m], g);
                }
                grid_barrier(w, ++epoch);
                if (b < rows) {
                    rmsnorm_oneplus_hidden(w.norm[b], l.post_attention_layernorm, w.ar[b], a.post_norm_eps, smem.rot.shared, w.hidden[b]);
                    rmsnorm_oneplus_hidden(w.ar[b], l.pre_feedforward_layernorm, w.norm[b], a.rms_norm_eps, smem.rot.shared);
                }
                grid_barrier(w, ++epoch);
            } else if (stage == 2u) {
                const auto pg = make_proj(l, kMuseMlpGate);
                const auto pu = make_proj(l, kMuseMlpUp);
                const std::uint32_t off_u = rows * pg.n * pg.splits;
                constexpr std::uint32_t kMG = kInter / 128u;
                const std::uint32_t total_g = rows * kMG * 2u;
                for (std::uint32_t ow = gwave; ow < total_g; ow += kTotalWaves) {
                    const std::uint32_t m = ow / (kMG * 2u);
                    const std::uint32_t rem = ow - m * (kMG * 2u);
                    if (rem < kMG) {
                        rotate_out_group_row(pg, w.accum, rows, m, w.mlp_gate[m], rem);
                    } else {
                        rotate_out_group_row(pu, w.accum + off_u, rows, m, w.mlp_up[m], rem - kMG);
                    }
                }
                grid_barrier(w, ++epoch);
            } else {
                const auto pd = make_proj(l, kMuseMlpDown);
                constexpr std::uint32_t kHG = kHidden / 128u;
                const std::uint32_t total_g = rows * kHG;
                for (std::uint32_t ow = gwave; ow < total_g; ow += kTotalWaves) {
                    const std::uint32_t m = ow / kHG;
                    const std::uint32_t g = ow - m * kHG;
                    rotate_out_group_row(pd, w.accum, rows, m, w.norm[m], g);
                }
                grid_barrier(w, ++epoch);
                if (b < rows) {
                    rmsnorm_oneplus_hidden(w.norm[b], l.post_feedforward_layernorm, w.hidden[b], a.post_norm_eps, smem.rot.shared, w.ar[b]);
                }
                grid_barrier(w, ++epoch);
            }
        }

        for (std::uint32_t tp = 0u; tp < a.tap_count; ++tp) {
            if (a.tap_layers[tp] == vlayer && a.tap_outputs[tp] != nullptr) {
                if (b < rows) {
                    bf16_t* dst_row = a.tap_outputs[tp] + static_cast<std::size_t>(b) * kHidden;
                    for (std::uint32_t i = t; i < kHidden; i += kThreads) {
                        dst_row[i] = w.hidden[b][i];
                    }
                }
            }
        }
    }

    if (b < rows) {
        bf16_t* dst_row = a.output + static_cast<std::size_t>(b) * kHidden;
        for (std::uint32_t i = t; i < kHidden; i += kThreads) {
            dst_row[i] = w.hidden[b][i];
        }
    }
}

__global__ void muse_verify_reset_sync_kernel(MuseVerifyWorkspace* w, MuseGlimmerVerifyMegakernelArgs args) {
    w->arrival = 0u;
    w->epoch = 0u;
    w->args = args;
    if (args.error_word != nullptr) *args.error_word = 0u;
}

bool cooperative_verify_ready(int device, const void* fn) {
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

bool build_verify_layer_descs(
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
        d.splits[kMuseO] = 9u;
        d.splits[kMuseMlpGate] = 3u;
        d.splits[kMuseMlpUp] = 3u;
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

std::size_t muse_glimmer_verify_megakernel_workspace_bytes() noexcept {
    return sizeof(MuseVerifyWorkspace) + 256u;
}

bool muse_glimmer_verify_megakernel_env_enabled() noexcept {
    const char* v = std::getenv("SHELF_MUSE_GLIMMER_VERIFY_MEGAKERNEL");
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "ON") == 0 ||
           std::strcmp(v, "on") == 0;
}

Status preinit_muse_glimmer_verify_megakernel(
    const DirectModelState& st,
    const std::vector<runtime::WeightSlot>& weights,
    const std::vector<runtime::StaticParameterSlot>& params) noexcept {
    if (!muse_glimmer_verify_megakernel_env_enabled()) return Status::make_ok();
    if (st.hidden_size != kHidden || st.q_features != kQuery ||
        st.kv_features != kKv || st.intermediate_size != kInter ||
        st.head_dim != kHeadDim || st.layers.empty() || weights.empty() || params.empty()) {
        return Status::make_ok();
    }
    std::vector<MuseGlimmerLayerDesc> descs;
    if (!build_verify_layer_descs(st, weights.data(), params.data(), descs)) {
        return Status::make_ok();
    }
    return st.verify_megakernel_state.ensure_initialized(descs, nullptr);
}

Status try_muse_glimmer_verify_megakernel(
    const DirectModelState& st,
    const bf16_t* input_hidden,
    bf16_t* output_hidden,
    void* scratch_workspace,
    std::size_t scratch_workspace_bytes,
    execution::HostExecutionContext& ctx,
    hipStream_t stream,
    bool& executed) {
    executed = false;
    if (!muse_glimmer_verify_megakernel_env_enabled()) return Status::make_ok();
    const bool role_ok = (ctx.role == runtime::ExecutionRole::Verify) ||
                         (ctx.role == runtime::ExecutionRole::Decode && !st.hidden_taps.empty());
    if (!role_ok ||
        scratch_workspace == nullptr || scratch_workspace_bytes < sizeof(MuseVerifyWorkspace) ||
        ctx.actual_rows < 1u || ctx.actual_rows > kMuseVerifyMaxRows ||
        ctx.num_requests != 1u || ctx.num_prefill_requests != 0u ||
        ctx.mm_embed_count != 0u || ctx.tp_active || ctx.value_trace ||
        ctx.layer_override_count != 0u || ctx.prefix_capture_count != 0u ||
        ctx.mrope_pos_3d != nullptr || ctx.rope_positions != nullptr ||
        ctx.spec.tree_anc_offsets != nullptr || ctx.spec.tree_row_parent != nullptr ||
        st.hidden_taps.size() > kMuseVerifyMaxTaps ||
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
            kernel_fn = reinterpret_cast<const void*>(muse_glimmer_persistent_verify_kernel<true, 5u>);
        } else if (ctx.model_state.kv_rotg4.format.k_bits == 4u) {
            kernel_fn = reinterpret_cast<const void*>(muse_glimmer_persistent_verify_kernel<true, 4u>);
        } else {
            return Status::make_ok();
        }
    } else {
        kernel_fn = reinterpret_cast<const void*>(muse_glimmer_persistent_verify_kernel<false, 0u>);
    }

    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || !cooperative_verify_ready(device, kernel_fn)) {
        return Status::make_ok();
    }

    if (!st.verify_megakernel_state.initialized()) {
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &cap_st) == hipSuccess &&
            cap_st != hipStreamCaptureStatusNone) {
            return Status::make_ok();
        }
        std::vector<MuseGlimmerLayerDesc> descs;
        if (!build_verify_layer_descs(st, ctx.weights, ctx.host_parameters, descs)) {
            return Status::make_ok();
        }
        Status init_st = st.verify_megakernel_state.ensure_initialized(descs, stream);
        if (!init_st.ok()) return init_st;
    }

    const MuseGlimmerSparseConfig scfg = read_sparse_config_from_env();

    MuseGlimmerVerifyMegakernelArgs args{};
    args.workspace = scratch_workspace;
    args.input = input_hidden;
    args.output = output_hidden;
    args.layers = st.verify_megakernel_state.d_layers();
    args.rope_inv_freq = ctx.rope_inv_freq;
    args.rope_table_stride = ctx.rope_table_stride;
    args.positions = ctx.row_positions;
    args.slots = ctx.row_sequence_slots;
    args.table = ctx.model_state.block_table;
    args.kv_rotg4 = ctx.model_state.kv_rotg4;
    args.kv_bf16 = ctx.model_state.kv_bf16;
    args.rows = ctx.actual_rows;
    args.layer_count = st.verify_megakernel_state.layer_count();
    args.rms_norm_eps = st.rms_norm_eps;
    args.post_norm_eps = st.post_norm_eps;
    args.sm_scale = st.sm_scale;
    args.error_word = st.verify_megakernel_state.d_error_word();
    args.tap_count = static_cast<std::uint32_t>(st.hidden_taps.size());
    for (std::size_t tp = 0u; tp < st.hidden_taps.size(); ++tp) {
        args.tap_layers[tp] = st.hidden_taps[tp];
        args.tap_outputs[tp] = static_cast<bf16_t*>(ctx.external_outputs[4u + tp]);
        if (args.tap_outputs[tp] == nullptr) {
            return Status::invalid_state("muse_glimmer verify mk: null hidden tap", __FILE__, __LINE__);
        }
    }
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
    }

    auto* ws_ptr = static_cast<MuseVerifyWorkspace*>(args.workspace);
    muse_verify_reset_sync_kernel<<<1u, 1u, 0, stream>>>(ws_ptr, args);
    void* kargs[] = {&ws_ptr};
    const hipError_t err = hipLaunchCooperativeKernel(
        kernel_fn,
        dim3(kGrid), dim3(kThreads), kargs, 0, stream);
    if (err != hipSuccess) {
        return Status::hip_error("muse_glimmer_persistent_verify_kernel", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    execution::record_physical_launch(2u);
    execution::record_optimized_op();
    executed = true;
    return Status::make_ok();
}

}
