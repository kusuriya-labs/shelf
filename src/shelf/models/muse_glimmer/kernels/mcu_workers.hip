#if defined(SHELF_GPU_MCU_HSACO)

#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/kernels/device/softmax.h>
#include <shelf/kernels/device/wave32_reduce.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/fused/detail/rotg4_encode.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <shelf/models/muse_glimmer/kernels/exl3_sdot4_device.h>
#include <shelf/models/muse_glimmer/kernels/mcu_abi.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace shelf::muse_glimmer {
namespace {

using namespace shelf::kernel;
using namespace shelf::kernel::exl3_detail;
using namespace shelf::kernel::exl3_detail::mul24;

constexpr std::uint32_t kThreads = 256u;
constexpr std::uint32_t kHidden = kMuseMcuHidden;
constexpr std::uint32_t kQuery = kMuseMcuQuery;
constexpr std::uint32_t kKv = kMuseMcuKv;
constexpr std::uint32_t kInter = kMuseMcuInter;
constexpr std::uint32_t kHeadDim = kMuseMcuHeadDim;
constexpr std::uint32_t kQHeads = kMuseMcuQHeads;
constexpr std::uint32_t kKvHeads = kMuseMcuKvHeads;
constexpr std::uint32_t kQPerKv = kMuseMcuQPerKv;
constexpr std::uint32_t kPageTokens = 16u;
constexpr std::uint32_t kRingCap = kMuseMcuRingCap;
constexpr std::uint32_t kMaxCtrlPages = kMuseMcuMaxCtrlPages;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kSqrt128 = 11.313708498984761f;

constexpr std::uint32_t kProjN[kMuseProjCount] = {
    kQuery, kKv, kKv, kQuery, kHidden, kInter, kInter, kHidden};
constexpr std::uint32_t kProjK[kMuseProjCount] = {
    kHidden, kHidden, kHidden, kHidden, kQuery, kHidden, kHidden, kInter};

template <class T>
__device__ __forceinline__ T vector_live(T value) {
    asm volatile("" : "+v"(value));
    return value;
}

__device__ __forceinline__ float rotg4_sign_mul(float v, std::uint32_t index, std::uint32_t salt) {
    std::uint32_t x = index * 2654435761u + salt * 40503u + 12345u;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return __uint_as_float(__float_as_uint(v) ^ ((x & 1u) << 31u));
}

__device__ __forceinline__ float load_bf16(const bf16_t* ptr, std::uint32_t i) {
    return bf16_to_f32(ptr[i]);
}

__device__ __forceinline__ bf16_t to_bf16(float x) {
    return bf16_t{f32_to_bf16_rne_device(x)};
}

__device__ __forceinline__ void grid_barrier_dyn(
    std::uint32_t* arrival_ptr, std::uint32_t* epoch_ptr,
    std::uint32_t epoch, std::uint32_t grid_size) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0u) {
        const std::uint32_t old = __scoped_atomic_fetch_add(
            arrival_ptr, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (old == epoch * grid_size - 1u) {
            __scoped_atomic_store_n(epoch_ptr, epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(epoch_ptr, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < epoch) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

struct McuProjection {
    const std::uint16_t* trellis;
    const std::uint16_t* suh;
    const std::uint16_t* svh;
    std::uint32_t k;
    std::uint32_t n;
    std::uint32_t bits;
    std::uint32_t splits;
};

__device__ __forceinline__ McuProjection make_proj(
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

__device__ __forceinline__ void rmsnorm_direct_hidden(
    const bf16_t* in, const bf16_t* param, bf16_t* dst, float eps, float* partial) {
    const float inv = inverse_rms_hidden(in, eps, partial);
    for (std::uint32_t i = threadIdx.x; i < kHidden; i += kThreads) {
        const float n = (load_bf16(in, i) * inv) * load_bf16(param, i);
        dst[i] = to_bf16(n);
    }
}

__device__ __forceinline__ void rotate_in_2g_raw(
    const std::uint16_t* suh, std::uint32_t k, const bf16_t* in, const bf16_t* up,
    std::int8_t* codes, float* scales, std::uint32_t g, float* shared, float* peaks) {
    const std::uint32_t t = threadIdx.x & 127u;
    const std::uint32_t group = g + (threadIdx.x >> 7u);
    const std::uint32_t col = group * 128u + t;
    const bool valid = group < k / 128u;
    float v = 0.0f;
    if (valid) {
        v = load_bf16(in, col);
        if (up != nullptr) {
            const float sig = v / (1.0f + __expf(-v));
            v = sig * load_bf16(up, col);
        }
        v *= f16_bits_to_f32(suh[col]);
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
    const McuProjection& p, const std::int8_t* codes, const float* scales,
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
    if (lane < 16u) {
        tmp[static_cast<std::size_t>(split) * p.n + nt * 16u + lane] = val;
    }
}

__device__ __forceinline__ void rotate_out_group(
    const McuProjection& p, const float* tmp, bf16_t* out, std::uint32_t group) {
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

struct RotG4KvCtx {
    std::uint8_t* k_pool;
    std::uint8_t* v_pool;
    std::uint8_t* k_host_pool;
    std::uint8_t* v_host_pool;
    std::uint16_t* k_sink_pool;
    std::uint16_t* v_sink_pool;
    const std::uint32_t* page_sink_ids;
    std::uint64_t vram_vecs_per_layer;
    std::uint64_t host_vecs_per_layer;
    std::uint64_t sink_elems_slot;
    std::uint64_t sink_elems_layer;
    std::uint32_t vram_pages;
    std::uint32_t sink_tokens;
    std::uint32_t sink_slots;
    std::uint32_t sink_slot_tokens;
};

template <std::uint32_t kKBits>
__device__ __forceinline__ void kv_append_rotg4_warp(
    const RotG4KvCtx& kv, std::uint32_t layer, std::uint32_t phys,
    std::uint32_t pos, std::uint32_t kvh, const bf16_t* k_vec, const bf16_t* v_vec) {
    using namespace shelf::kernel::detail::rotg4;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t d0 = lane * 4u;
    const std::uint32_t page_off = pos % kPageTokens;

    const std::uint32_t d0v = vector_live(d0);
    float kx[4];
    float vx[4];
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        kx[e] = rotg4_sign_mul(load_bf16(k_vec, d0 + e), d0v + e, kSaltKQ);
        vx[e] = rotg4_sign_mul(load_bf16(v_vec, d0 + e), d0v + e, kSaltVO);
    }
    wht128_warp(kx, lane);
    wht128_warp(vx, lane);

    const std::uint32_t sid =
        (kv.sink_tokens > 0u && pos < kv.sink_tokens &&
         kv.page_sink_ids != nullptr && kv.sink_slots > 0u &&
         page_off < kv.sink_slot_tokens)
            ? kv.page_sink_ids[phys]
            : 0xFFFFFFFFu;
    if (sid < kv.sink_slots && kv.k_sink_pool != nullptr && kv.v_sink_pool != nullptr) {
        const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(kKvHeads) * kHeadDim;
        const std::uint64_t soff =
            static_cast<std::uint64_t>(layer) * kv.sink_elems_layer +
            static_cast<std::uint64_t>(sid) * kv.sink_elems_slot +
            static_cast<std::uint64_t>(page_off) * sink_elems_tok +
            static_cast<std::uint64_t>(kvh) * kHeadDim + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            kv.k_sink_pool[soff + e] = __half_as_ushort(__float2half(kx[e]));
            kv.v_sink_pool[soff + e] = __half_as_ushort(__float2half(vx[e]));
        }
    }

    const bool is_host = (kv.k_host_pool != nullptr && kv.v_host_pool != nullptr && phys >= kv.vram_pages);
    const std::uint32_t local_page = is_host ? (phys - kv.vram_pages) : phys;
    const std::uint64_t vecs_per_layer = is_host ? kv.host_vecs_per_layer : kv.vram_vecs_per_layer;
    const std::uint64_t vec =
        static_cast<std::uint64_t>(layer) * vecs_per_layer +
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
__device__ __forceinline__ void attend_page_16q_lowreg(
    const MuseGlimmerMegakernelArgs& a, const RotG4KvCtx& kv, MuseMcuWorkspace& w,
    std::uint32_t layer, std::uint32_t phys,
    std::uint32_t page_start, std::uint32_t min_pos, std::uint32_t vis_tokens,
    std::uint32_t kvh, std::uint32_t split, float sm_scale,
    float (&k_lds)[8][132], float (&v_lds)[8][132]) {
    using namespace shelf::kernel::detail::rotg4;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t d0 = lane * 4u;
    const float scale_log2 = sm_scale * kLog2E;

    #pragma clang loop unroll(disable)
    for (std::uint32_t half = 0u; half < 2u; ++half) {
        const std::uint32_t tok_ld = half * 8u + wave;
        const std::uint32_t p_ld = page_start + tok_ld;
        float kval[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float vval[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p_ld >= min_pos && p_ld < vis_tokens) {
            if constexpr (kIsRotG4) {
                constexpr std::uint32_t kKSlotBytes = (kKBits == 5u) ? 88u : 72u;
                constexpr std::uint32_t kVSlotBytes = 72u;
                const std::uint32_t sid =
                    (kv.sink_tokens > 0u && p_ld < kv.sink_tokens &&
                     kv.page_sink_ids != nullptr && kv.sink_slots > 0u &&
                     tok_ld < kv.sink_slot_tokens)
                        ? kv.page_sink_ids[phys]
                        : 0xFFFFFFFFu;
                if (sid < kv.sink_slots && kv.k_sink_pool != nullptr && kv.v_sink_pool != nullptr) {
                    const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(kKvHeads) * kHeadDim;
                    const std::uint64_t soff =
                        static_cast<std::uint64_t>(layer) * kv.sink_elems_layer +
                        static_cast<std::uint64_t>(sid) * kv.sink_elems_slot +
                        static_cast<std::uint64_t>(tok_ld) * sink_elems_tok +
                        static_cast<std::uint64_t>(kvh) * kHeadDim + d0;
                    #pragma unroll
                    for (std::uint32_t e = 0u; e < 4u; ++e) {
                        kval[e] = __half2float(__ushort_as_half(kv.k_sink_pool[soff + e]));
                        vval[e] = __half2float(__ushort_as_half(kv.v_sink_pool[soff + e]));
                    }
                } else {
                    const bool is_host =
                        (kv.k_host_pool != nullptr && kv.v_host_pool != nullptr && phys >= kv.vram_pages);
                    const std::uint32_t local_page = is_host ? (phys - kv.vram_pages) : phys;
                    const std::uint64_t vecs_per_layer =
                        is_host ? kv.host_vecs_per_layer : kv.vram_vecs_per_layer;
                    const std::uint64_t vec =
                        static_cast<std::uint64_t>(layer) * vecs_per_layer +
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

        #pragma clang loop unroll(disable)
        for (std::uint32_t q_sub = 0u; q_sub < 2u; ++q_sub) {
            const std::uint32_t qh = kvh * kQPerKv + q_sub * 8u + wave;
            float qr[4];
            if constexpr (kIsRotG4) {
                const std::uint32_t d0v = vector_live(d0);
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    qr[e] = rotg4_sign_mul(load_bf16(w.q_ready, qh * kHeadDim + d0 + e), d0v + e, kSaltKQ);
                }
                wht128_warp(qr, lane);
            } else {
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    qr[e] = load_bf16(w.q_ready, qh * kHeadDim + d0 + e);
                }
            }
            float4 acc = *reinterpret_cast<const float4*>(&w.attn_out_part[qh][split][d0]);
            float mv = w.attn_m_part[qh][split];
            float lv = w.attn_l_part[qh][split];
            #pragma clang loop unroll(disable)
            for (std::uint32_t sub = 0u; sub < 8u; ++sub) {
                const std::uint32_t p = page_start + half * 8u + sub;
                if (p < min_pos || p >= vis_tokens) continue;
                const float4 kf = *reinterpret_cast<const float4*>(&k_lds[sub][d0]);
                const float4 vf = *reinterpret_cast<const float4*>(&v_lds[sub][d0]);
                const float dot = qr[0] * kf.x + qr[1] * kf.y + qr[2] * kf.z + qr[3] * kf.w;
                const float s = device::wave32_sum(dot) * scale_log2;
                const float m_new = fmaxf(mv, s);
                const float al = (mv > -1e29f)
                    ? ((m_new == mv) ? 1.0f : device::fast_exp2_f32(mv - m_new))
                    : 0.0f;
                const float wt = device::fast_exp2_f32(s - m_new);
                lv = lv * al + wt;
                mv = m_new;
                acc.x = acc.x * al + wt * vf.x;
                acc.y = acc.y * al + wt * vf.y;
                acc.z = acc.z * al + wt * vf.z;
                acc.w = acc.w * al + wt * vf.w;
            }
            *reinterpret_cast<float4*>(&w.attn_out_part[qh][split][d0]) = acc;
            if (lane == 0u) {
                w.attn_m_part[qh][split] = mv;
                w.attn_l_part[qh][split] = lv;
            }
        }
        __syncthreads();
    }
}

template <bool kIsRotG4, std::uint32_t kKBits>
__device__ __forceinline__ void muse_mcu_decode_impl(const MuseGlimmerMcuDecodeArgs* in_args) {
    __shared__ MuseGlimmerLayerDesc s_ld;
    __shared__ RotG4KvCtx s_kv;
    __shared__ struct {
        MuseMcuWorkspace* ws;
        const std::uint32_t* table;
        std::uint32_t pos;
        std::uint32_t cur_phys;
        std::uint32_t max_pages;
        std::uint32_t vis_tokens;
        std::uint32_t total_vis_pages;
        std::uint32_t allow_sparse;
        std::uint32_t base_epoch;
        std::uint32_t sink_p;
        std::uint32_t local_begin;
        std::uint32_t far_cnt;
        std::uint32_t ring_cap_eff;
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

    if (t == 0u) {
        const auto& da0 = *in_args;
        const auto& a0 = da0.mk;
        auto* w0 = static_cast<MuseMcuWorkspace*>(a0.workspace);
        const std::uint32_t pos0 = *a0.positions;
        const std::uint32_t slot0 = *a0.slots;
        const std::uint32_t cur_lp0 = pos0 / kPageTokens;
        const std::uint32_t max_p0 = kIsRotG4 ? a0.kv_rotg4.num_pages : a0.kv_bf16.num_pages;
        std::uint32_t ok0 = (w0 != nullptr && da0.active_grid >= 2u &&
                             (da0.active_grid & 1u) == 0u && da0.active_grid <= kMuseMcuMaxGrid)
                                ? 1u
                                : 0u;
        const std::uint32_t* tbl0 = nullptr;
        std::uint32_t cphys0 = 0u;
        if (ok0 != 0u && slot0 < a0.table.max_sequences && cur_lp0 < a0.table.block_table_stride) {
            tbl0 = a0.table.block_tables + static_cast<std::size_t>(slot0) * a0.table.block_table_stride;
            cphys0 = tbl0[cur_lp0];
            if (cphys0 >= max_p0) ok0 = 0u;
        } else {
            ok0 = 0u;
        }
        std::uint32_t allow_sp = a0.sparse_decode_enabled != 0u ? 1u : 0u;
        if (allow_sp != 0u && da0.fallback_state != nullptr) {
            const std::uint32_t sm = __scoped_atomic_load_n(
                &da0.fallback_state->sparse_mode, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
            const std::uint32_t rw = __scoped_atomic_load_n(
                &da0.fallback_state->rewind_this_step, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
            if (sm == 0u || rw != 0u) allow_sp = 0u;
        }
        s_ctx.ws = w0;
        s_ctx.table = tbl0;
        s_ctx.pos = pos0;
        s_ctx.cur_phys = cphys0;
        s_ctx.max_pages = max_p0;
        s_ctx.vis_tokens = pos0 + 1u;
        s_ctx.total_vis_pages = (pos0 + kPageTokens) / kPageTokens;
        s_ctx.allow_sparse = allow_sp;
        const std::uint32_t sp0 = a0.sparse_sink_pages;
        const std::uint32_t lb0 =
            s_ctx.total_vis_pages > a0.sparse_local_pages ? (s_ctx.total_vis_pages - a0.sparse_local_pages) : 0u;
        const std::uint32_t fc0 = lb0 > sp0 ? (lb0 - sp0) : 0u;
        const std::uint32_t sc0 =
            (a0.sparse_topk_auto_scale != 0u) ? max(a0.sparse_topk_max_pages, fc0 >> 5u) : a0.sparse_topk_max_pages;
        s_ctx.sink_p = sp0;
        s_ctx.local_begin = lb0;
        s_ctx.far_cnt = fc0;
        s_ctx.ring_cap_eff = (a0.sparse_force_all_pages != 0u) ? kRingCap : min(kRingCap, sc0);
        s_ctx.base_epoch = (w0 != nullptr)
            ? __scoped_atomic_load_n(&w0->epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)
            : 0u;
        if constexpr (kIsRotG4) {
            const auto& kv0 = a0.kv_rotg4;
            const std::uint32_t vp0 = kv0.vram_num_pages != 0u ? kv0.vram_num_pages : kv0.num_pages;
            const std::uint64_t sink_tok_elems = static_cast<std::uint64_t>(kKvHeads) * kHeadDim;
            const std::uint64_t sink_slot_elems = static_cast<std::uint64_t>(kv0.sink_slot_tokens) * sink_tok_elems;
            s_kv.k_pool = kv0.k_pool;
            s_kv.v_pool = kv0.v_pool;
            s_kv.k_host_pool = kv0.k_host_pool;
            s_kv.v_host_pool = kv0.v_host_pool;
            s_kv.k_sink_pool = kv0.k_sink_pool;
            s_kv.v_sink_pool = kv0.v_sink_pool;
            s_kv.page_sink_ids = kv0.page_sink_ids;
            s_kv.vram_vecs_per_layer = static_cast<std::uint64_t>(vp0) * kPageTokens * kKvHeads;
            s_kv.host_vecs_per_layer = static_cast<std::uint64_t>(kv0.host_num_pages) * kPageTokens * kKvHeads;
            s_kv.sink_elems_slot = sink_slot_elems;
            s_kv.sink_elems_layer = static_cast<std::uint64_t>(kv0.sink_slots) * sink_slot_elems;
            s_kv.vram_pages = vp0;
            s_kv.sink_tokens = kv0.format.sink_tokens;
            s_kv.sink_slots = kv0.sink_slots;
            s_kv.sink_slot_tokens = kv0.sink_slot_tokens;
        }
        s_ctx.valid = ok0;
        if (ok0 == 0u && b == 0u && a0.error_word != nullptr) atomicOr(a0.error_word, 1u);
    }
    __syncthreads();
    if (s_ctx.valid == 0u) return;

    const auto& da = *in_args;
    const MuseGlimmerMegakernelArgs& a = da.mk;
    auto& w = *static_cast<MuseMcuWorkspace*>(a.workspace);
    const std::uint32_t grid_size = da.active_grid;
    const std::uint32_t total_waves = grid_size * 8u;
    const std::uint32_t max_splits = grid_size >> 1u;

    std::uint32_t epoch = s_ctx.base_epoch;
    if (b == 0u && t == 0u) {
        w.tail_risk_max = 0.0f;
        w.used_sparse_any = 0u;
    }
    if (b == 0u) {
        for (std::uint32_t i = t; i < kHidden; i += kThreads) {
            w.hidden[i] = a.input[i];
        }
    }
    grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);

    for (std::uint32_t layer = 0u; layer < a.layer_count; ++layer) {
        {
            const auto* ld_src = reinterpret_cast<const std::uint32_t*>(&a.layers[layer]);
            auto* ld_dst = reinterpret_cast<std::uint32_t*>(&s_ld);
            constexpr std::uint32_t kLdWords = sizeof(MuseGlimmerLayerDesc) / sizeof(std::uint32_t);
            if (t < kLdWords) ld_dst[t] = ld_src[t];
        }
        __syncthreads();
        const MuseGlimmerLayerDesc& l = s_ld;

        if (b == 0u) {
            rmsnorm_oneplus_hidden(w.hidden, l.input_layernorm, w.norm, a.rms_norm_eps, smem.rot.shared);
        }
        grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);

#pragma nounroll
        for (std::uint32_t stage = 0u; stage < 4u; ++stage) {
            const std::uint32_t first = stage == 0u ? kMuseQ :
                                        stage == 1u ? kMuseO :
                                        stage == 2u ? kMuseMlpGate : kMuseMlpDown;
            const std::uint32_t count = stage == 0u ? 4u :
                                        stage == 2u ? 2u : 1u;
            const std::uint32_t groups_per_proj = kProjK[first] / 256u;
            const std::uint32_t total_rot_tasks = groups_per_proj * count;
            for (std::uint32_t rt = b; rt < total_rot_tasks; rt += grid_size) {
                const std::uint32_t p = rt / groups_per_proj;
                const std::uint32_t grp2 = rt - p * groups_per_proj;
                const auto pr = make_proj(l, first + p);
                const bf16_t* x = (stage == 1u) ? w.gated_ctx :
                                  (stage == 3u) ? w.mlp_gate : w.norm;
                const bf16_t* up = (stage == 3u) ? w.mlp_up : nullptr;
                rotate_in_2g_raw(pr.suh, pr.k, x, up, w.codes[p], w.scales[p], grp2 * 2u,
                                 smem.rot.shared, smem.rot.peaks);
            }
            grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);

            std::uint32_t task_base = 0u;
            std::uint32_t accum_base = 0u;
#pragma nounroll
            for (std::uint32_t p = 0u; p < count; ++p) {
                const auto pr = make_proj(l, first + p);
                const std::uint32_t tasks = (pr.n >> 4u) * pr.splits;
                const std::uint32_t end = task_base + tasks;
                const std::uint32_t first_round = (task_base / total_waves) * total_waves;
                for (std::uint32_t wt = first_round + gwave; wt < end; wt += total_waves) {
                    if (wt >= task_base) {
                        run_gemv_wave_task(pr, w.codes[p], w.scales[p], w.accum + accum_base,
                                           wt - task_base, lane);
                    }
                }
                task_base = end;
                accum_base += pr.n * pr.splits;
            }
            grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);

            if (stage == 0u) {
                const std::uint32_t off_k = kProjN[kMuseQ] * l.splits[kMuseQ];
                const std::uint32_t off_v = off_k + kProjN[kMuseK] * l.splits[kMuseK];
                const std::uint32_t off_g = off_v + kProjN[kMuseV] * l.splits[kMuseV];
                if (gwave < 32u) {
                    rotate_out_group(make_proj(l, kMuseQ), w.accum, w.q, gwave);
                } else if (gwave < 64u) {
                    rotate_out_group(make_proj(l, kMuseAttnGate), w.accum + off_g, w.attn_gate, gwave - 32u);
                } else if (gwave < 66u) {
                    rotate_out_group(make_proj(l, kMuseK), w.accum + off_k, w.k, gwave - 64u);
                } else if (gwave < 68u) {
                    rotate_out_group(make_proj(l, kMuseV), w.accum + off_v, w.v, gwave - 66u);
                }
                grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);

                const std::uint32_t pos = s_ctx.pos;
                const std::uint32_t cur_phys = s_ctx.cur_phys;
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
                        kv_append_rotg4_warp<kKBits>(s_kv, layer, cur_phys, pos, kvh,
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
                    if (l.sliding_window == 0u && s_ctx.allow_sparse != 0u) {
                        update_centroid_inline_warp(
                            a, l.global_layer_index, cur_phys, pos, kvh,
                            w.k_ready + kvh * kHeadDim);
                    }
                } else if (b == (grid_size - 1u) && t == 0u) {
                    for (std::uint32_t kh = 0u; kh < kKvHeads; ++kh) {
                        w.ring_tail[kh] = 0u;
                        w.ctrl_pass[kh] = 0u;
                        w.ctrl_hi[kh] = -1e30f;
                        for (std::uint32_t g = 0u; g < kQPerKv; ++g) {
                            w.base_lse[kh][g] = -1e30f;
                        }
                    }
                }
                grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);

                const std::uint32_t max_pages = s_ctx.max_pages;
                const std::uint32_t vis_tokens = s_ctx.vis_tokens;
                const std::uint32_t total_vis_pages = s_ctx.total_vis_pages;
                const std::uint32_t* table = s_ctx.table;
                const std::uint32_t min_pos =
                    (l.sliding_window != 0u && vis_tokens > l.sliding_window)
                        ? (vis_tokens - l.sliding_window)
                        : 0u;
                const std::uint32_t first_page = min_pos / kPageTokens;
                const std::uint32_t vis_pages_span = total_vis_pages - first_page;

                const bool use_sparse_ctrl =
                    (s_ctx.allow_sparse != 0u) &&
                    (l.sliding_window == 0u) &&
                    (a.sparse_force_all_pages != 0u || vis_tokens > a.sparse_min_context) &&
                    (a.sparse_k_centroid != nullptr) &&
                    (a.sparse_k_radius != nullptr) &&
                    (l.global_layer_index < a.sparse_num_global_layers) &&
                    (total_vis_pages > a.sparse_sink_pages + a.sparse_local_pages + 4u) &&
                    ((total_vis_pages - a.sparse_sink_pages - a.sparse_local_pages) <= kMaxCtrlPages) &&
                    (a.sparse_force_all_pages == 0u ||
                     (total_vis_pages - a.sparse_sink_pages - a.sparse_local_pages) <= kRingCap);

                const std::uint32_t kvh = b / max_splits;
                const std::uint32_t local_b = b - kvh * max_splits;
                const std::uint32_t split = vector_live(local_b);
                const std::uint32_t qh0 = vector_live(kvh * kQPerKv + wave);
                const std::uint32_t qh1 = qh0 + 8u;
                const std::uint32_t d0 = vector_live(lane * 4u);
                *reinterpret_cast<float4*>(&w.attn_out_part[qh0][split][d0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(&w.attn_out_part[qh1][split][d0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (lane == 0u) {
                    w.attn_m_part[qh0][split] = -1e30f;
                    w.attn_l_part[qh0][split] = 0.0f;
                    w.attn_m_part[qh1][split] = -1e30f;
                    w.attn_l_part[qh1][split] = 0.0f;
                }
                const std::uint32_t sink_p = s_ctx.sink_p;
                const std::uint32_t local_begin = s_ctx.local_begin;
                const std::uint32_t far_cnt = s_ctx.far_cnt;
                const std::uint32_t ring_cap_eff = s_ctx.ring_cap_eff;
                const std::uint32_t num_passes = use_sparse_ctrl ? 2u : 1u;
                if (use_sparse_ctrl && b == 0u && t == 0u) w.used_sparse_any = 1u;

                #pragma clang loop unroll(disable)
                for (std::uint32_t pass = 0u; pass < num_passes; ++pass) {
                    const std::uint32_t loop_cnt =
                        !use_sparse_ctrl
                            ? vis_pages_span
                            : (pass == 0u ? (sink_p + a.sparse_local_pages) : min(w.ring_tail[kvh], ring_cap_eff));
                    for (std::uint32_t idx = split; idx < loop_cnt; idx += max_splits) {
                        const std::uint32_t lp =
                            !use_sparse_ctrl
                                ? (first_page + idx)
                                : (pass == 0u ? ((idx < sink_p) ? idx : (local_begin + (idx - sink_p)))
                                              : w.ring_pages[kvh][idx]);
                        const std::uint32_t phys = table[lp];
                        if (phys >= max_pages) {
                            if (t == 0u && a.error_word != nullptr) atomicOr(a.error_word, 1u);
                            break;
                        }
                        attend_page_16q_lowreg<kIsRotG4, kKBits>(
                            a, s_kv, w, layer, phys, lp * kPageTokens, min_pos, vis_tokens, kvh, split, a.sm_scale,
                            smem.attn.k_lds, smem.attn.v_lds);
                    }
                    if (!use_sparse_ctrl || pass != 0u) break;
                    if (lane == 0u) {
                        auto publish_lse = [&](std::uint32_t g_loc, std::uint32_t qh_i) {
                            const float mv = w.attn_m_part[qh_i][split];
                            const float lv = w.attn_l_part[qh_i][split];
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
                        publish_lse(wave, qh0);
                        publish_lse(wave + 8u, qh1);
                    }
                    grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);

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
                        grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);
                    } else {
                        for (std::uint32_t i = t; i < kQPerKv * kHeadDim; i += kThreads) {
                            smem.ctrl.q[i / kHeadDim][i % kHeadDim] =
                                w.q_ready[(kvh * kQPerKv + (i / kHeadDim)) * kHeadDim + (i % kHeadDim)];
                        }
                        if (t < kQPerKv) smem.ctrl.lse[t] = w.base_lse[kvh][t];
                        __syncthreads();

                        const float scale_log2 = a.sm_scale * kLog2E;
                        const std::uint32_t d0 = lane * 4u;
                        const std::uint32_t stride_waves = max_splits * 8u;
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
                                #pragma clang loop unroll(disable)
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
                            #pragma clang loop unroll(disable)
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
                        grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);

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
                                    const std::uint32_t wcnt =
                                        static_cast<std::uint32_t>(device::wave32_sum(static_cast<float>(cnt)));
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
                                float rej_max = -1e30f;
                                for (std::uint32_t wv = 0u; wv < 8u; ++wv) rej_max = fmaxf(rej_max, smem.ctrl.red_f[wv]);
                                if (rej_max > -1e29f) {
                                    const float risk = device::fast_exp2_f32(fminf(rej_max, 20.0f));
                                    atomicMax(reinterpret_cast<int*>(&w.tail_risk_max), __float_as_int(fmaxf(risk, 0.0f)));
                                }
                            }
                        }
                        grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);
                    }
                }
                grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);

                if (b < kQHeads) {
                    const std::uint32_t qh = vector_live(b);
                    const std::uint32_t d0 = vector_live(lane * 4u);
                    float pm = -1e30f;
                    float pl = 0.0f;
                    float po[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (std::uint32_t s = wave; s < max_splits; s += 8u) {
                        const float ms = w.attn_m_part[qh][s];
                        const float ls = w.attn_l_part[qh][s];
                        if (ls > 0.0f && ms > -1e29f) {
                            const float4 ov = *reinterpret_cast<const float4*>(&w.attn_out_part[qh][s][d0]);
                            const float m_new = fmaxf(pm, ms);
                            const float a_old = (pm > -1e29f)
                                ? ((m_new == pm) ? 1.0f : device::fast_exp2_f32(pm - m_new))
                                : 0.0f;
                            const float a_cur = (m_new == ms) ? 1.0f : device::fast_exp2_f32(ms - m_new);
                            pl = pl * a_old + ls * a_cur;
                            pm = m_new;
                            po[0] = po[0] * a_old + ov.x * a_cur;
                            po[1] = po[1] * a_old + ov.y * a_cur;
                            po[2] = po[2] * a_old + ov.z * a_cur;
                            po[3] = po[3] * a_old + ov.w * a_cur;
                        }
                    }
                    *reinterpret_cast<float4*>(&smem.red.out[wave][d0]) = make_float4(po[0], po[1], po[2], po[3]);
                    if (lane == 0u) {
                        smem.red.m[wave] = pm;
                        smem.red.l[wave] = pl;
                    }
                    __syncthreads();
                    if (wave == 0u) {
                        float m_max = -1e30f;
                        for (std::uint32_t wv = 0u; wv < 8u; ++wv) m_max = fmaxf(m_max, smem.red.m[wv]);
                        float sum_l = 0.0f;
                        float out_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        #pragma clang loop unroll(disable)
                        for (std::uint32_t wv = 0u; wv < 8u; ++wv) {
                            const float ms = smem.red.m[wv];
                            const float ls = smem.red.l[wv];
                            if (ls > 0.0f && ms > -1e29f) {
                                const float sc = (ms == m_max) ? 1.0f : device::fast_exp2_f32(ms - m_max);
                                sum_l += ls * sc;
                                const float4 ov = *reinterpret_cast<const float4*>(&smem.red.out[wv][d0]);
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
                            const std::uint32_t d0v = vector_live(d0);
                            shelf::kernel::detail::rotg4::wht128_warp(out_v, lane);
                            #pragma unroll
                            for (std::uint32_t e = 0u; e < 4u; ++e) {
                                out_v[e] = rotg4_sign_mul(
                                    out_v[e], d0v + e, shelf::kernel::detail::rotg4::kSaltVO);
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
                grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);
            } else if (stage == 1u) {
                const auto po = make_proj(l, kMuseO);
                if (gwave < kHidden / 128u) {
                    rotate_out_group(po, w.accum, w.norm, gwave);
                }
                grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);
                if (b == 0u) {
                    rmsnorm_oneplus_hidden(w.norm, l.post_attention_layernorm, w.ar, a.post_norm_eps, smem.rot.shared, w.hidden);
                    rmsnorm_oneplus_hidden(w.ar, l.pre_feedforward_layernorm, w.norm, a.rms_norm_eps, smem.rot.shared);
                }
                grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);
            } else if (stage == 2u) {
                const auto pg = make_proj(l, kMuseMlpGate);
                const auto pu = make_proj(l, kMuseMlpUp);
                const std::uint32_t off_u = pg.n * pg.splits;
                constexpr std::uint32_t kMG = kInter / 128u;
                if (gwave < kMG) {
                    rotate_out_group(pg, w.accum, w.mlp_gate, gwave);
                } else if (gwave < kMG * 2u) {
                    rotate_out_group(pu, w.accum + off_u, w.mlp_up, gwave - kMG);
                }
                grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);
            } else {
                const auto pd = make_proj(l, kMuseMlpDown);
                if (gwave < kHidden / 128u) {
                    rotate_out_group(pd, w.accum, w.norm, gwave);
                }
                grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);
                if (b == 0u) {
                    rmsnorm_oneplus_hidden(w.norm, l.post_feedforward_layernorm, w.hidden, a.post_norm_eps, smem.rot.shared, w.ar);
                }
                grid_barrier_dyn(&w.arrival, &w.epoch, ++epoch, grid_size);
            }
        }
    }

    if (b == 0u) {
        if (a.output != nullptr) {
            for (std::uint32_t i = t; i < kHidden; i += kThreads) {
                a.output[i] = w.hidden[i];
            }
        }
        if (t == 0u && da.fallback_state != nullptr) {
            da.fallback_state->last_tail_risk = w.tail_risk_max;
            da.fallback_state->used_sparse_this_step = w.used_sparse_any;
            da.fallback_state->anchor_pos = s_ctx.pos;
        }
    }
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8)))
void shelf_gpu_mcu_muse_glimmer_decode_rotg4_k5(const MuseGlimmerMcuDecodeArgs* in_args) {
    muse_mcu_decode_impl<true, 5u>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8)))
void shelf_gpu_mcu_muse_glimmer_decode_rotg4_k4(const MuseGlimmerMcuDecodeArgs* in_args) {
    muse_mcu_decode_impl<true, 4u>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8)))
void shelf_gpu_mcu_muse_glimmer_decode_bf16(const MuseGlimmerMcuDecodeArgs* in_args) {
    muse_mcu_decode_impl<false, 0u>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8)))
void shelf_gpu_mcu_muse_glimmer_lm_head_sample(const MuseGlimmerMcuLmHeadArgs* in_args) {
    __shared__ alignas(16) std::uint8_t s_args_buf[sizeof(MuseGlimmerMcuLmHeadArgs)];
    __shared__ std::uint32_t s_base_epoch;
    __shared__ union {
        struct {
            float shared[256];
            float peaks[8];
        } rot;
        struct {
            float epi[128];
            float top1_v[32];
            std::int32_t top1_i[32];
            float top2_v[32];
        } lm;
    } smem;

    const std::uint32_t t = threadIdx.x;
    const std::uint32_t b = blockIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;

    {
        const auto* src_u32 = reinterpret_cast<const std::uint32_t*>(in_args);
        auto* dst_u32 = reinterpret_cast<std::uint32_t*>(s_args_buf);
        constexpr std::uint32_t kArgsWords = sizeof(MuseGlimmerMcuLmHeadArgs) / sizeof(std::uint32_t);
        for (std::uint32_t i = t; i < kArgsWords; i += kThreads) {
            dst_u32[i] = src_u32[i];
        }
    }
    __syncthreads();

    const auto& a = *vector_live(reinterpret_cast<const MuseGlimmerMcuLmHeadArgs*>(s_args_buf));
    auto* wptr = static_cast<MuseMcuWorkspace*>(a.workspace);
    if (t == 0u) {
        s_base_epoch = (wptr != nullptr)
            ? __scoped_atomic_load_n(&wptr->lm_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)
            : 0u;
    }
    __syncthreads();
    if (wptr == nullptr || a.active_grid == 0u || a.active_grid > kMuseMcuMaxGrid) {
        ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
        return;
    }
    auto& w = *vector_live(wptr);
    const std::uint32_t grid_size = vector_live(a.active_grid);
    std::uint32_t epoch = vector_live(s_base_epoch);

    if (b == 0u) {
        const bf16_t* h_in = a.hidden_in != nullptr ? a.hidden_in : w.hidden;
        if (a.selected_out != nullptr) {
            for (std::uint32_t i = t; i < kHidden; i += kThreads) {
                a.selected_out[i] = h_in[i];
            }
        }
        rmsnorm_direct_hidden(h_in, a.final_norm_param, w.norm, a.rms_norm_eps, smem.rot.shared);
    }
    grid_barrier_dyn(&w.lm_arrival, &w.lm_epoch, ++epoch, grid_size);

    constexpr std::uint32_t kRotGroups = kHidden / 256u;
    for (std::uint32_t rt = b; rt < kRotGroups; rt += grid_size) {
        rotate_in_2g_raw(a.lm_suh, kHidden, w.norm, nullptr, w.codes[0], w.scales[0], rt * 2u,
                         smem.rot.shared, smem.rot.peaks);
    }
    grid_barrier_dyn(&w.lm_arrival, &w.lm_epoch, ++epoch, grid_size);

    const std::uint32_t n_groups = a.lm_head_rows >> 7u;
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(a.lm_trellis);
    const auto* q_u32 = reinterpret_cast<const std::uint32_t*>(w.codes[0]);
    const float* q_sc = w.scales[0];
    constexpr std::uint32_t kGroups = kHidden >> 7u;
    const float mult = a.output_multiplier;
    const float cap = a.final_logit_softcapping;
    const float inv_cap = cap > 0.0f ? (1.0f / cap) : 0.0f;
    const bool use_cap = cap > 0.0f && isfinite(inv_cap);

    float best1_v = -FLT_MAX;
    std::int32_t best1_i = 0;
    float best2_v = -FLT_MAX;

    auto push_cand = [&](float v, std::int32_t idx) {
        if (v > best1_v) {
            best2_v = best1_v;
            best1_v = v;
            best1_i = idx;
        } else if (v > best2_v) {
            best2_v = v;
        }
    };

    for (std::uint32_t ng = b; ng < n_groups; ng += grid_size) {
        const std::uint32_t nt = ng * 8u + wave;
        float val = 0.0f;
        if (a.lm_bits == 6u) {
            val = detail::exl3_sdot4_wave_b1<6u>(trellis, q_u32, q_sc, kHidden, nt, 0u, kGroups, lane);
        } else if (a.lm_bits == 5u) {
            val = detail::exl3_sdot4_wave_b1<5u>(trellis, q_u32, q_sc, kHidden, nt, 0u, kGroups, lane);
        } else {
            val = detail::exl3_sdot4_wave_b1<4u>(trellis, q_u32, q_sc, kHidden, nt, 0u, kGroups, lane);
        }
        if (lane < 16u) {
            smem.lm.epi[wave * 16u + lane] = val;
        }
        __syncthreads();
        if (wave == 0u) {
            const std::uint32_t d = lane * 4u;
            const std::uint32_t col = ng * 128u + d;
            float v0 = smem.lm.epi[d + 0u];
            float v1 = smem.lm.epi[d + 1u];
            float v2 = smem.lm.epi[d + 2u];
            float v3 = smem.lm.epi[d + 3u];
            fwht128(v0, v1, v2, v3, lane);
            float o[4];
            o[0] = (v0 * kInvSqrt128) * f16_bits_to_f32(a.lm_svh[col + 0u]) * mult;
            o[1] = (v1 * kInvSqrt128) * f16_bits_to_f32(a.lm_svh[col + 1u]) * mult;
            o[2] = (v2 * kInvSqrt128) * f16_bits_to_f32(a.lm_svh[col + 2u]) * mult;
            o[3] = (v3 * kInvSqrt128) * f16_bits_to_f32(a.lm_svh[col + 3u]) * mult;
            if (use_cap) {
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    o[e] = cap * tanhf(o[e] * inv_cap);
                }
            }
            if (a.write_logits != 0u && a.logits_out != nullptr) {
                *reinterpret_cast<float4*>(a.logits_out + col) = make_float4(o[0], o[1], o[2], o[3]);
            }
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                const std::uint32_t cid = col + e;
                if (cid < a.vocab_size) {
                    push_cand(o[e], static_cast<std::int32_t>(cid));
                }
            }
        }
        __syncthreads();
    }

    if (wave == 0u) {
        smem.lm.top1_v[lane] = best1_v;
        smem.lm.top1_i[lane] = best1_i;
        smem.lm.top2_v[lane] = best2_v;
    }
    __syncthreads();
    if (t == 0u) {
        float cb1 = -FLT_MAX;
        std::int32_t ci1 = 0;
        float cb2 = -FLT_MAX;
        for (std::uint32_t l = 0u; l < 32u; ++l) {
            const float v1 = smem.lm.top1_v[l];
            const std::int32_t i1 = smem.lm.top1_i[l];
            const float v2 = smem.lm.top2_v[l];
            if (v1 > cb1) {
                cb2 = fmaxf(cb1, v2);
                cb1 = v1;
                ci1 = i1;
            } else if (v1 > cb2) {
                cb2 = v1;
            }
        }
        w.lm_top1_val[b] = cb1;
        w.lm_top1_id[b] = ci1;
        w.lm_top2_val[b] = cb2;
    }
    grid_barrier_dyn(&w.lm_arrival, &w.lm_epoch, ++epoch, grid_size);

    if (b == 0u && t == 0u) {
        float g1 = -FLT_MAX;
        std::int32_t gi1 = 0;
        float g2 = -FLT_MAX;
        for (std::uint32_t g = 0u; g < grid_size; ++g) {
            const float v1 = w.lm_top1_val[g];
            const std::int32_t i1 = w.lm_top1_id[g];
            const float v2 = w.lm_top2_val[g];
            if (v1 > g1) {
                g2 = fmaxf(g1, v2);
                g1 = v1;
                gi1 = i1;
            } else if (v1 > g2) {
                g2 = v1;
            }
        }
        const float margin = (g2 > -1e29f) ? (g1 - g2) : 100.0f;
        std::uint32_t do_rewind = 0u;
        auto* fb = a.fallback_state;
        if (fb != nullptr) {
            const bool was_sparse =
                (fb->fallback_enabled != 0u) &&
                (fb->sparse_mode != 0u) &&
                (fb->rewind_this_step == 0u) &&
                (fb->used_sparse_this_step != 0u || fb->force_rewind_once != 0u);
            const bool anomaly =
                was_sparse &&
                ((fb->force_rewind_once != 0u) ||
                 (fb->last_tail_risk > fb->tail_risk_thresh && margin < fb->margin_thresh));
            if (anomaly) {
                fb->force_rewind_once = 0u;
                fb->rewind_this_step = 1u;
                fb->sparse_mode = 0u;
                fb->full_fallback_steps = kMuseMcuDefaultFullFallbackSteps;
                fb->fallback_count += 1u;
                fb->rewind_count += 1u;
                fb->last_margin = margin;
                do_rewind = 1u;
            } else {
                if (fb->rewind_this_step == 0u && fb->full_fallback_steps > 0u) {
                    fb->full_fallback_steps -= 1u;
                    if (fb->full_fallback_steps == 0u) fb->sparse_mode = 1u;
                }
                fb->rewind_this_step = 0u;
                fb->last_margin = margin;
                fb->last_token_id = gi1;
                fb->last_top1_logit = g1;
                fb->steps_executed += 1u;
                if (a.sampled_out != nullptr) *a.sampled_out = gi1;
                do_rewind = 0u;
            }
        } else {
            if (a.sampled_out != nullptr) *a.sampled_out = gi1;
        }
        if (a.rewind_flag != nullptr) {
            __scoped_atomic_store_n(a.rewind_flag, do_rewind, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

}
}

#endif
