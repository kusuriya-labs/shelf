#if defined(SHELF_GPU_MCU_HSACO)

#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_engine.h>
#include <shelf/kernels/device/softmax.h>
#include <shelf/kernels/device/wave32_reduce.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/fused/detail/rotg4_encode.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <shelf/kernels/optimized/sampling_common.h>
#include <shelf/models/muse_glimmer/kernels/exl3_sdot4_device.h>
#include <shelf/models/muse_glimmer/kernels/split_mcu_abi.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace shelf::muse_glimmer {
namespace {

using namespace shelf::kernel;
using namespace shelf::kernel::exl3_detail;
using namespace shelf::kernel::exl3_detail::mul24;

constexpr std::uint32_t kPageTokens = 16u;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kSqrt128 = 11.313708498984761f;

__device__ __forceinline__ void prof_mark(const MuseSplitDynamicArgs& d, std::uint32_t next_stage) {
    if (blockIdx.x == 0u && threadIdx.x == 0u && d.ctrl != nullptr && d.ctrl->prof_enabled != 0u) {
        const std::uint64_t now = static_cast<std::uint64_t>(wall_clock64());
        const std::uint32_t prev = d.ctrl->prof_last_stage;
        if (prev < 16u && now >= d.ctrl->prof_last_tick) {
            d.ctrl->prof_ticks[prev] += (now - d.ctrl->prof_last_tick);
        }
        d.ctrl->prof_last_tick = now;
        d.ctrl->prof_last_stage = next_stage;
    }
}

template <typename T>
__device__ __forceinline__ T vector_live(T value) {
    asm volatile("" : "+v"(value));
    return value;
}

__device__ __forceinline__ float load_bf16(const bf16_t* p, std::size_t idx) {
    return bf16_to_f32(p[idx]);
}

__device__ __forceinline__ bf16_t to_bf16(float v) {
    return bf16_t{f32_to_bf16_rne_device(v)};
}

__device__ __forceinline__ void quant_group_warp(
    const bf16_t* in,
    const std::uint16_t* suh,
    std::int8_t* dst_codes,
    float* dst_scale,
    std::uint32_t g,
    std::uint32_t lane) {
    const std::uint32_t base = g * 128u + lane * 4u;
    float v0 = load_bf16(in, base + 0u) * f16_bits_to_f32(suh[base + 0u]);
    float v1 = load_bf16(in, base + 1u) * f16_bits_to_f32(suh[base + 1u]);
    float v2 = load_bf16(in, base + 2u) * f16_bits_to_f32(suh[base + 2u]);
    float v3 = load_bf16(in, base + 3u) * f16_bits_to_f32(suh[base + 3u]);
    fwht128(v0, v1, v2, v3, lane);
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
    const float peak = device::wave32_max(
        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const float sc = peak / 127.0f;
    const float inv_sc = sc > 0.0f ? (1.0f / sc) : 0.0f;
    auto q8 = [&](float x) -> std::int8_t {
        const float r = sc > 0.0f ? fminf(fmaxf(rintf(x * inv_sc), -128.0f), 127.0f) : 0.0f;
        return static_cast<std::int8_t>(static_cast<std::int32_t>(r));
    };
    const std::uint32_t off = lane * 4u;
    dst_codes[off + 0u] = q8(v0);
    dst_codes[off + 1u] = q8(v1);
    dst_codes[off + 2u] = q8(v2);
    dst_codes[off + 3u] = q8(v3);
    if (lane == 0u) *dst_scale = sc;
}

__device__ __forceinline__ void quant_group_from_f32_warp(
    float v0, float v1, float v2, float v3,
    const std::uint16_t* suh,
    std::int8_t* dst_group_codes,
    float* dst_scale,
    std::uint32_t g,
    std::uint32_t m,
    std::uint32_t lane,
    float* dst_gbias = nullptr) {
    const std::uint32_t base = g * 128u + lane * 4u;
    v0 *= f16_bits_to_f32(suh[base + 0u]);
    v1 *= f16_bits_to_f32(suh[base + 1u]);
    v2 *= f16_bits_to_f32(suh[base + 2u]);
    v3 *= f16_bits_to_f32(suh[base + 3u]);
    fwht128(v0, v1, v2, v3, lane);
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
    const float peak = device::wave32_max(
        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const float sc = peak / 127.0f;
    const float inv_sc = sc > 0.0f ? (1.0f / sc) : 0.0f;
    auto q8 = [&](float x) -> std::int8_t {
        const float r = sc > 0.0f ? fminf(fmaxf(rintf(x * inv_sc), -128.0f), 127.0f) : 0.0f;
        return static_cast<std::int8_t>(static_cast<std::int32_t>(r));
    };
    const std::int8_t c0 = q8(v0);
    const std::int8_t c1 = q8(v1);
    const std::int8_t c2 = q8(v2);
    const std::int8_t c3 = q8(v3);
    const std::uint32_t packed =
        static_cast<std::uint32_t>(static_cast<std::uint8_t>(c0)) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(c1)) << 8u) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(c2)) << 16u) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(c3)) << 24u);
    const std::uint32_t s = lane >> 2u;
    const std::uint32_t h = (lane >> 1u) & 1u;
    const std::uint32_t in_h = (lane & 1u) * 4u;
    *reinterpret_cast<std::uint32_t*>(
        dst_group_codes + (s * 2u + h) * (kSplitMaxRows * 8u) + m * 8u + in_h) = packed;
    if (lane == 0u) *dst_scale = sc;
    if (dst_gbias != nullptr) {
        std::int32_t ssum = static_cast<std::int32_t>(c0) + static_cast<std::int32_t>(c1) +
                            static_cast<std::int32_t>(c2) + static_cast<std::int32_t>(c3);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ssum += __shfl_xor(ssum, o);
        if (lane == 0u) *dst_gbias = 3.5f * static_cast<float>(ssum);
    }
}

template <std::uint32_t kThreads = 256u>
__device__ __forceinline__ float inverse_rms_hidden_cta(
    const bf16_t* in, float eps, float* partial) {
    constexpr std::uint32_t kWaves = kThreads >> 5u;
    const std::uint32_t t = threadIdx.x;
    const auto* in4 = reinterpret_cast<const uint4*>(in);
    float sum = 0.0f;
    for (std::uint32_t i = t; i < kSplitHidden / 8u; i += kThreads) {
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
        for (std::uint32_t k = 0u; k < kWaves; ++k) s += partial[k];
        partial[0] = rsqrtf(s / static_cast<float>(kSplitHidden) + eps);
    }
    __syncthreads();
    return partial[0];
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
    const float na0 = a0 * inv;
    const float na1 = a1 * inv;
    const float nb0 = b0 * inv;
    const float nb1 = b1 * inv;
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
        const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(kSplitKvHeads) * kSplitHeadDim;
        const std::uint64_t sink_elems_slot =
            static_cast<std::uint64_t>(kv.sink_slot_tokens) * sink_elems_tok;
        const std::uint64_t sink_elems_layer =
            static_cast<std::uint64_t>(kv.sink_slots) * sink_elems_slot;
        const std::uint64_t soff =
            static_cast<std::uint64_t>(vlayer) * sink_elems_layer +
            static_cast<std::uint64_t>(sid) * sink_elems_slot +
            static_cast<std::uint64_t>(page_off) * sink_elems_tok +
            static_cast<std::uint64_t>(kvh) * kSplitHeadDim + d0;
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
        static_cast<std::uint64_t>(stride_pages) * kPageTokens * kSplitKvHeads;
    const std::uint64_t vec =
        static_cast<std::uint64_t>(vlayer) * vecs_per_layer +
        (static_cast<std::uint64_t>(local_page) * kPageTokens + page_off) * kSplitKvHeads + kvh;
    constexpr std::uint32_t kKSlotBytes = (kKBits == 5u) ? 88u : 72u;
    constexpr std::uint32_t kVSlotBytes = 72u;
    std::uint8_t* k_dst = (is_host ? kv.k_host_pool : kv.k_pool) + vec * kKSlotBytes;
    std::uint8_t* v_dst = (is_host ? kv.v_host_pool : kv.v_pool) + vec * kVSlotBytes;
    encode_rotg4_128_warp<kKBits>(kx, lane, k_dst);
    encode_rotg4_128_warp<4u>(vx, lane, v_dst);
}

__device__ __forceinline__ void kv_append_bf16_warp(
    const state::PagedKVPoolBF16View& kv, std::uint32_t layer, std::uint32_t phys,
    std::uint32_t pos, std::uint32_t kvh, const bf16_t* k_vec, const bf16_t* v_vec) {
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t d0 = lane * 4u;
    const std::uint32_t page_off = pos % kPageTokens;
    const std::uint64_t off =
        static_cast<std::uint64_t>(layer) * kv.elems_per_layer +
        static_cast<std::uint64_t>(phys) * kv.elems_per_page +
        static_cast<std::uint64_t>(page_off) * kv.elems_per_token +
        static_cast<std::uint64_t>(kvh) * kSplitHeadDim + d0;
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        kv.k_pool[off + e] = k_vec[d0 + e];
        kv.v_pool[off + e] = v_vec[d0 + e];
    }
}

__device__ __forceinline__ void update_centroid_inline_warp(
    const MuseSplitDynamicArgs& a, std::uint32_t global_layer_idx,
    std::uint32_t phys, std::uint32_t pos, std::uint32_t kvh, const bf16_t* k_vec) {
    if (a.sparse_k_centroid == nullptr || a.sparse_k_radius == nullptr ||
        global_layer_idx >= a.sparse_num_global_layers || phys >= a.sparse_kv_num_pages) {
        return;
    }
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t d0 = lane * 4u;
    const std::uint32_t page_off = pos % kPageTokens;
    const std::size_t head_idx =
        (static_cast<std::size_t>(global_layer_idx) * a.sparse_kv_num_pages + phys) * kSplitKvHeads + kvh;
    const std::size_t off = head_idx * kSplitHeadDim + d0;
    if (page_off == 0u) {
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            a.sparse_k_centroid[off + e] = k_vec[d0 + e];
        }
        if (lane == 0u) a.sparse_k_radius[head_idx] = 0.0f;
    } else {
        const float inv_cnt = 1.0f / static_cast<float>(page_off + 1u);
        float dsq = 0.0f;
        float mu[4];
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            const float old_m = load_bf16(a.sparse_k_centroid, off + e);
            const float kv = load_bf16(k_vec, d0 + e);
            const float new_m = old_m + (kv - old_m) * inv_cnt;
            mu[e] = new_m;
            const float dm = new_m - old_m;
            dsq += dm * dm;
        }
        const float dnorm = sqrtf(fmaxf(device::wave32_sum(dsq), 0.0f));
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
__device__ __forceinline__ void load_page_to_lds(
    const MuseSplitDynamicArgs& a,
    std::uint32_t vlayer,
    std::uint32_t phys,
    std::uint32_t page_base,
    std::uint32_t min_pos_any,
    std::uint32_t max_vis_tokens,
    std::uint32_t kvh,
    float (&k_lds)[kPageTokens][kSplitHeadDim],
    float (&v_lds)[kPageTokens][kSplitHeadDim]) {
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;
    const std::uint32_t d0 = lane * 4u;

    for (std::uint32_t tok = wave; tok < kPageTokens; tok += 8u) {
        const std::uint32_t pos = page_base + tok;
        const bool in_range = (pos >= min_pos_any) && (pos < max_vis_tokens);
        float kv_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float kv_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (in_range) {
            if constexpr (kIsRotG4) {
                using namespace shelf::kernel::detail::rotg4;
                const auto& rkv = a.kv_rotg4;
                const std::uint32_t vphys = vector_live(phys);
                const std::uint32_t vlayer_l = vector_live(vlayer);
                const std::uint32_t vram_pages = rkv.vram_num_pages != 0u ? rkv.vram_num_pages : rkv.num_pages;
                const bool is_host = (rkv.k_host_pool != nullptr && rkv.v_host_pool != nullptr && vphys >= vram_pages);
                const std::uint32_t local_page = is_host ? (vphys - vram_pages) : vphys;
                const std::uint32_t stride_pages = is_host ? rkv.host_num_pages : vram_pages;
                const std::uint64_t vecs_per_layer =
                    static_cast<std::uint64_t>(stride_pages) * kPageTokens * kSplitKvHeads;
                constexpr std::uint32_t kKSlotBytes = (kKBits == 5u) ? 88u : 72u;
                constexpr std::uint32_t kVSlotBytes = 72u;
                const std::uint32_t sid =
                    (rkv.format.sink_tokens > 0u && pos < rkv.format.sink_tokens &&
                     rkv.page_sink_ids != nullptr && rkv.sink_slots > 0u &&
                     tok < rkv.sink_slot_tokens)
                        ? rkv.page_sink_ids[vphys]
                        : 0xFFFFFFFFu;
                if (sid < rkv.sink_slots && rkv.k_sink_pool != nullptr && rkv.v_sink_pool != nullptr) {
                    const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(kSplitKvHeads) * kSplitHeadDim;
                    const std::uint64_t sink_elems_slot =
                        static_cast<std::uint64_t>(rkv.sink_slot_tokens) * sink_elems_tok;
                    const std::uint64_t sink_elems_layer =
                        static_cast<std::uint64_t>(rkv.sink_slots) * sink_elems_slot;
                    const std::uint64_t soff =
                        static_cast<std::uint64_t>(vlayer_l) * sink_elems_layer +
                        static_cast<std::uint64_t>(sid) * sink_elems_slot +
                        static_cast<std::uint64_t>(tok) * sink_elems_tok +
                        static_cast<std::uint64_t>(kvh) * kSplitHeadDim + d0;
                    #pragma unroll
                    for (std::uint32_t e = 0u; e < 4u; ++e) {
                        kv_k[e] = __half2float(__ushort_as_half(rkv.k_sink_pool[soff + e]));
                        kv_v[e] = __half2float(__ushort_as_half(rkv.v_sink_pool[soff + e]));
                    }
                } else {
                    const std::uint64_t vec =
                        static_cast<std::uint64_t>(vlayer_l) * vecs_per_layer +
                        (static_cast<std::uint64_t>(local_page) * kPageTokens + tok) * kSplitKvHeads + kvh;
                    decode_rotg4_128_rot4(
                        (is_host ? rkv.k_host_pool : rkv.k_pool) + vec * kKSlotBytes,
                        kKBits, lane, kv_k);
                    decode_rotg4_128_rot4(
                        (is_host ? rkv.v_host_pool : rkv.v_pool) + vec * kVSlotBytes,
                        4u, lane, kv_v);
                }
            } else {
                const auto& bkv = a.kv_bf16;
                const std::uint64_t off =
                    static_cast<std::uint64_t>(vlayer) * bkv.elems_per_layer +
                    static_cast<std::uint64_t>(phys) * bkv.elems_per_page +
                    static_cast<std::uint64_t>(tok) * bkv.elems_per_token +
                    static_cast<std::uint64_t>(kvh) * kSplitHeadDim + d0;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    kv_k[e] = load_bf16(bkv.k_pool, off + e);
                    kv_v[e] = load_bf16(bkv.v_pool, off + e);
                }
            }
        }
        *reinterpret_cast<float4*>(&k_lds[tok][d0]) = make_float4(kv_k[0], kv_k[1], kv_k[2], kv_k[3]);
        *reinterpret_cast<float4*>(&v_lds[tok][d0]) = make_float4(kv_v[0], kv_v[1], kv_v[2], kv_v[3]);
    }
    __syncthreads();
}

template <bool kIsRotG4>
__device__ __forceinline__ void load_q_row(
    const MuseSplitWorkspace& w,
    std::uint32_t m,
    std::uint32_t qh,
    std::uint32_t d0,
    float (&qv)[4]) {
    if constexpr (kIsRotG4) {
        const float4 q4 = *reinterpret_cast<const float4*>(&w.q_rot[m][qh * kSplitHeadDim + d0]);
        qv[0] = q4.x;
        qv[1] = q4.y;
        qv[2] = q4.z;
        qv[3] = q4.w;
    } else {
        const bf16_t* qp = w.q_ready[m] + qh * kSplitHeadDim + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) qv[e] = load_bf16(qp, e);
    }
}

template <bool kIsRotG4>
__device__ __forceinline__ void attend_page_regs(
    const MuseSplitDynamicArgs& d,
    const MuseSplitWorkspace& w,
    std::uint32_t sliding_window,
    std::uint32_t qh,
    std::uint32_t page_base,
    std::uint32_t m_base,
    std::uint32_t local_rows,
    float sm_scale_log2,
    const float (&k_lds)[kPageTokens][kSplitHeadDim],
    const float (&v_lds)[kPageTokens][kSplitHeadDim],
    float (&m_cur)[kSplitAttnRowChunk],
    float (&l_cur)[kSplitAttnRowChunk],
    float (&ov)[kSplitAttnRowChunk][4]) {
    const std::uint32_t d0 = (threadIdx.x & 31u) * 4u;
    const bool has_tree = (d.has_tree_mask != 0u);
    #pragma unroll
    for (std::uint32_t lm = 0u; lm < kSplitAttnRowChunk; ++lm) {
        if (lm >= local_rows) break;
        const std::uint32_t m = m_base + lm;
        const std::uint32_t pm = static_cast<std::uint32_t>(d.positions[m]);
        const std::uint32_t rvis = pm + 1u;
        const std::uint32_t rmin =
            (sliding_window > 0u && pm >= sliding_window) ? (pm - sliding_window + 1u) : 0u;
        if (page_base + kPageTokens <= rmin) continue;
        std::uint32_t tree_page_mask = 0xFFFFu;
        if (has_tree) {
            const std::uint32_t cend =
                (d.tree_committed_end_rows != nullptr) ? d.tree_committed_end_rows[m] : d.tree_committed_end;
            if (page_base + kPageTokens > cend) {
                tree_page_mask = 0u;
                if (page_base < cend) {
                    const std::uint32_t cnt = cend - page_base;
                    tree_page_mask = (cnt >= kPageTokens) ? 0xFFFFu : ((1u << cnt) - 1u);
                }
                const std::uint32_t ab = d.tree_anc_offsets[m];
                const std::uint32_t ae = d.tree_anc_offsets[m + 1u];
                for (std::uint32_t ai = ab; ai < ae; ++ai) {
                    const std::uint32_t ap = d.tree_anc_positions[ai];
                    if (ap >= page_base && ap < page_base + kPageTokens) {
                        tree_page_mask |= (1u << (ap - page_base));
                    }
                }
                if (tree_page_mask == 0u) continue;
            }
        } else {
            if (page_base >= rvis) continue;
        }
        float qv[4];
        load_q_row<kIsRotG4>(w, m, qh, d0, qv);
        float mc = m_cur[lm];
        float lc = l_cur[lm];
        float o0 = ov[lm][0], o1 = ov[lm][1], o2 = ov[lm][2], o3 = ov[lm][3];
        for (std::uint32_t tok = 0u; tok < kPageTokens; ++tok) {
            const std::uint32_t pos = page_base + tok;
            if (pos < rmin) continue;
            if (has_tree) {
                if ((tree_page_mask & (1u << tok)) == 0u) continue;
            } else {
                if (pos >= rvis) continue;
            }
            const float4 k4 = *reinterpret_cast<const float4*>(&k_lds[tok][d0]);
            const float dot = device::wave32_sum(
                qv[0] * k4.x + qv[1] * k4.y + qv[2] * k4.z + qv[3] * k4.w);
            const float sc_log2 = dot * sm_scale_log2;
            const float m_new = fmaxf(mc, sc_log2);
            const float alpha = (mc > -1e29f) ? device::fast_exp2_f32(mc - m_new) : 0.0f;
            const float p = device::fast_exp2_f32(sc_log2 - m_new);
            lc = lc * alpha + p;
            const float4 v4 = *reinterpret_cast<const float4*>(&v_lds[tok][d0]);
            o0 = o0 * alpha + p * v4.x;
            o1 = o1 * alpha + p * v4.y;
            o2 = o2 * alpha + p * v4.z;
            o3 = o3 * alpha + p * v4.w;
            mc = m_new;
        }
        m_cur[lm] = mc;
        l_cur[lm] = lc;
        ov[lm][0] = o0;
        ov[lm][1] = o1;
        ov[lm][2] = o2;
        ov[lm][3] = o3;
    }
    __syncthreads();
}

__device__ __forceinline__ std::uint32_t load_max_vis_tokens(
    const MuseSplitDynamicArgs& d,
    std::uint32_t rows) {
    std::uint32_t max_vis = 0u;
    const bool has_tree = (d.has_tree_mask != 0u);
    for (std::uint32_t m = 0u; m < rows; ++m) {
        const std::uint32_t rv = static_cast<std::uint32_t>(d.positions[m]) + 1u;
        if (rv > max_vis) max_vis = rv;
        if (has_tree) {
            const std::uint32_t cend =
                (d.tree_committed_end_rows != nullptr) ? d.tree_committed_end_rows[m] : d.tree_committed_end;
            if (cend > max_vis) max_vis = cend;
            const std::uint32_t ab = d.tree_anc_offsets[m];
            const std::uint32_t ae = d.tree_anc_offsets[m + 1u];
            for (std::uint32_t ai = ab; ai < ae; ++ai) {
                const std::uint32_t av = d.tree_anc_positions[ai] + 1u;
                if (av > max_vis) max_vis = av;
            }
        }
    }
    return max_vis;
}

__device__ __forceinline__ void load_attn_minmax(
    const MuseSplitDynamicArgs& d,
    const MuseGlimmerLayerDesc& l,
    std::uint32_t rows,
    std::uint32_t& min_pos_any,
    std::uint32_t& max_vis_tokens) {
    min_pos_any = UINT32_MAX;
    max_vis_tokens = 0u;
    const bool has_tree = (d.has_tree_mask != 0u);
    for (std::uint32_t m = 0u; m < rows; ++m) {
        const std::uint32_t pm = static_cast<std::uint32_t>(d.positions[m]);
        const std::uint32_t rv = pm + 1u;
        const std::uint32_t rmin =
            (l.sliding_window > 0u && pm >= l.sliding_window)
                ? (pm - l.sliding_window + 1u)
                : 0u;
        if (rmin < min_pos_any) min_pos_any = rmin;
        if (rv > max_vis_tokens) max_vis_tokens = rv;
        if (has_tree) {
            const std::uint32_t cend =
                (d.tree_committed_end_rows != nullptr) ? d.tree_committed_end_rows[m] : d.tree_committed_end;
            if (cend > max_vis_tokens) max_vis_tokens = cend;
            const std::uint32_t ab = d.tree_anc_offsets[m];
            const std::uint32_t ae = d.tree_anc_offsets[m + 1u];
            for (std::uint32_t ai = ab; ai < ae; ++ai) {
                const std::uint32_t av = d.tree_anc_positions[ai] + 1u;
                if (av > max_vis_tokens) max_vis_tokens = av;
            }
        }
    }
    if (min_pos_any == UINT32_MAX) min_pos_any = 0u;
}

template <bool kIsRotG4, std::uint32_t kKBits>
__device__ void qkv_rot_append_impl(const MuseSplitLayerNodeArgs* na) {
    const MuseSplitDynamicArgs& d = *na->dyn;
    prof_mark(d, 2u);
    MuseSplitWorkspace& w = *d.workspace;
    const std::uint32_t rows = d.rows;
    const std::uint32_t b = blockIdx.x;
    if (b >= rows) return;
    const std::uint32_t lidx = na->layer_idx;
    const MuseGlimmerLayerDesc& l = d.layers[lidx];
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;
    const double* rope_inv = d.rope_inv_freq + static_cast<std::size_t>(l.rope_table_index) * d.rope_table_stride;

    __shared__ bf16_t s_head[8][kSplitHeadDim];

    const std::uint32_t pos_b = static_cast<std::uint32_t>(d.positions[b]);
    const std::uint32_t rope_pos_b =
        (d.rope_positions != nullptr) ? static_cast<std::uint32_t>(d.rope_positions[b]) : pos_b;
    for (std::uint32_t qh = wave; qh < kSplitQHeads; qh += 8u) {
        const std::uint32_t col = qh * kSplitHeadDim + lane * 4u;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        #pragma unroll
        for (std::uint32_t sp = 0u; sp < kSplitQkvSplits; ++sp) {
            const float4 y = *reinterpret_cast<const float4*>(&w.accum_qkv[sp][b][col]);
            v0 += y.x;
            v1 += y.y;
            v2 += y.z;
            v3 += y.w;
        }
        fwht128(v0, v1, v2, v3, lane);
        const std::uint16_t* svh = l.svh[kMuseQ];
        s_head[wave][lane * 4u + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh[col + 0u]));
        s_head[wave][lane * 4u + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh[col + 1u]));
        s_head[wave][lane * 4u + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh[col + 2u]));
        s_head[wave][lane * 4u + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh[col + 3u]));
        __syncwarp();
        bf16_t* qdst = w.q_ready[b] + qh * kSplitHeadDim;
        weightless_norm_rope_head_warp(s_head[wave], qdst, d.rms_norm_eps, l.apply_rope != 0u, rope_inv, rope_pos_b);
        if constexpr (kIsRotG4) {
            __syncwarp();
            const std::uint32_t d0 = lane * 4u;
            float qr[4];
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                qr[e] = load_bf16(qdst, d0 + e) *
                        shelf::kernel::detail::rotg4::sign_of(d0 + e, shelf::kernel::detail::rotg4::kSaltKQ);
            }
            shelf::kernel::detail::rotg4::wht128_warp(qr, lane);
            *reinterpret_cast<float4*>(&w.q_rot[b][qh * kSplitHeadDim + d0]) =
                make_float4(qr[0], qr[1], qr[2], qr[3]);
        }
    }

    if (b < rows) {
        const std::uint32_t slot = static_cast<std::uint32_t>(d.slots[0]);
        const std::uint32_t* table =
            d.table.block_tables + static_cast<std::size_t>(slot) * d.table.block_table_stride;
        const std::uint32_t max_pages = kIsRotG4 ? d.kv_rotg4.num_pages : d.kv_bf16.num_pages;
        const std::uint32_t lp = pos_b / kPageTokens;
        const std::uint32_t phys =
            (lp < d.table.block_table_stride) ? table[lp] : UINT32_MAX;
        if (wave < 2u) {
            const std::uint32_t kvh = wave;
            const std::uint32_t kcol = kSplitQuery + kvh * kSplitHeadDim + lane * 4u;
            float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
            #pragma unroll
            for (std::uint32_t sp = 0u; sp < kSplitQkvSplits; ++sp) {
                const float4 y = *reinterpret_cast<const float4*>(&w.accum_qkv[sp][b][kcol]);
                kv0 += y.x;
                kv1 += y.y;
                kv2 += y.z;
                kv3 += y.w;
            }
            fwht128(kv0, kv1, kv2, kv3, lane);
            const std::uint16_t* ksvh = l.svh[kMuseK] + kvh * kSplitHeadDim;
            s_head[wave][lane * 4u + 0u] = to_bf16((kv0 * kInvSqrt128) * f16_bits_to_f32(ksvh[lane * 4u + 0u]));
            s_head[wave][lane * 4u + 1u] = to_bf16((kv1 * kInvSqrt128) * f16_bits_to_f32(ksvh[lane * 4u + 1u]));
            s_head[wave][lane * 4u + 2u] = to_bf16((kv2 * kInvSqrt128) * f16_bits_to_f32(ksvh[lane * 4u + 2u]));
            s_head[wave][lane * 4u + 3u] = to_bf16((kv3 * kInvSqrt128) * f16_bits_to_f32(ksvh[lane * 4u + 3u]));
            __syncwarp();
            weightless_norm_rope_head_warp(
                s_head[wave], w.k_ready[b] + kvh * kSplitHeadDim,
                d.rms_norm_eps, l.apply_rope != 0u, rope_inv, rope_pos_b);
        } else if (wave < 4u) {
            const std::uint32_t kvh = wave - 2u;
            const std::uint32_t vcol = kSplitQuery + kSplitKv + kvh * kSplitHeadDim + lane * 4u;
            float vv0 = 0.0f, vv1 = 0.0f, vv2 = 0.0f, vv3 = 0.0f;
            #pragma unroll
            for (std::uint32_t sp = 0u; sp < kSplitQkvSplits; ++sp) {
                const float4 y = *reinterpret_cast<const float4*>(&w.accum_qkv[sp][b][vcol]);
                vv0 += y.x;
                vv1 += y.y;
                vv2 += y.z;
                vv3 += y.w;
            }
            fwht128(vv0, vv1, vv2, vv3, lane);
            const std::uint16_t* vsvh = l.svh[kMuseV] + kvh * kSplitHeadDim;
            bf16_t* vdst = w.v_buf[b] + kvh * kSplitHeadDim + lane * 4u;
            vdst[0] = to_bf16((vv0 * kInvSqrt128) * f16_bits_to_f32(vsvh[lane * 4u + 0u]));
            vdst[1] = to_bf16((vv1 * kInvSqrt128) * f16_bits_to_f32(vsvh[lane * 4u + 1u]));
            vdst[2] = to_bf16((vv2 * kInvSqrt128) * f16_bits_to_f32(vsvh[lane * 4u + 2u]));
            vdst[3] = to_bf16((vv3 * kInvSqrt128) * f16_bits_to_f32(vsvh[lane * 4u + 3u]));
        }
        __syncthreads();
        if (wave < 2u) {
            const std::uint32_t kvh = wave;
            if (phys < max_pages) {
                const bf16_t* kv_k = w.k_ready[b] + kvh * kSplitHeadDim;
                const bf16_t* kv_v = w.v_buf[b] + kvh * kSplitHeadDim;
                if constexpr (kIsRotG4) {
                    kv_append_rotg4_warp<kKBits>(d.kv_rotg4, lidx, phys, pos_b, kvh, kv_k, kv_v);
                } else {
                    kv_append_bf16_warp(d.kv_bf16, lidx, phys, pos_b, kvh, kv_k, kv_v);
                }
            } else if (lane == 0u && d.error_word != nullptr) {
                atomicOr(d.error_word, 1u);
            }
        }
        if (l.global_layer_index != UINT32_MAX && d.sparse_k_centroid != nullptr && d.sparse_k_radius != nullptr) {
            __shared__ std::uint32_t s_is_last;
            __syncthreads();
            if (t == 0u) {
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                const std::uint32_t done = __scoped_atomic_fetch_add(
                    &w.kv_centroid_done[lidx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) + 1u;
                s_is_last = (done == rows) ? 1u : 0u;
            }
            __syncthreads();
            if (s_is_last != 0u) {
                if (t == 0u) w.kv_centroid_done[lidx] = 0u;
                if (wave < 2u) {
                    const std::uint32_t kvh = wave;
                    for (std::uint32_t m = 0u; m < rows; ++m) {
                        const std::uint32_t pm = d.positions[m];
                        const std::uint32_t lpm = pm / kPageTokens;
                        const std::uint32_t phm =
                            (lpm < d.table.block_table_stride) ? table[lpm] : UINT32_MAX;
                        if (phm < max_pages) {
                            update_centroid_inline_warp(
                                d, l.global_layer_index, phm, pm, kvh, w.k_ready[m] + kvh * kSplitHeadDim);
                        }
                    }
                }
            }
        }
        if (b == 0u && t == 0u) {
            const std::uint32_t max_vis = load_max_vis_tokens(d, rows);
            const std::uint32_t total_vis_pages = (max_vis + kPageTokens - 1u) / kPageTokens;
            const std::uint32_t sp_mode =
                (d.ctrl != nullptr)
                    ? __scoped_atomic_load_n(&d.ctrl->sparse_mode, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)
                    : 1u;
            const bool use_sp =
                (d.sparse_decode_enabled != 0u) &&
                (sp_mode != 0u) &&
                (l.sliding_window == 0u) &&
                (max_vis > d.sparse_min_context) &&
                (d.sparse_k_centroid != nullptr) &&
                (d.sparse_k_radius != nullptr) &&
                (l.global_layer_index < d.sparse_num_global_layers) &&
                (d.has_tree_mask == 0u || d.sparse_local_pages >= 2u) &&
                (total_vis_pages > d.sparse_sink_pages + d.sparse_local_pages + 4u) &&
                ((total_vis_pages - d.sparse_sink_pages - d.sparse_local_pages) <= kSplitMaxCtrlPages);
            w.layer_use_sparse = use_sp ? 1u : 0u;
            if (use_sp) {
                w.used_sparse_any = 1u;
                for (std::uint32_t kh = 0u; kh < kSplitKvHeads; ++kh) {
                    w.ring_tail[kh] = 0u;
                    w.ctrl_pass[kh] = 0u;
                    w.ctrl_hi[kh] = -1e30f;
                    for (std::uint32_t g = 0u; g < kSplitQPerKv; ++g) {
                        w.base_lse[kh][g] = -1e30f;
                    }
                }
            }
        }
    }
}

template <bool kIsRotG4, std::uint32_t kKBits>
__device__ void sparse_prot_impl(const MuseSplitLayerNodeArgs* na) {
    const MuseSplitDynamicArgs& d = *na->dyn;
    MuseSplitWorkspace& w = *d.workspace;
    if (w.layer_use_sparse == 0u) return;
    const std::uint32_t rows = d.rows;
    const std::uint32_t lidx = na->layer_idx;
    const MuseGlimmerLayerDesc& l = d.layers[lidx];
    const std::uint32_t b = blockIdx.x;
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;

    constexpr std::uint32_t kBaseBlocks = 2u * 2u * kSplitAttnSplits;
    const std::uint32_t m_half = b / kBaseBlocks;
    const std::uint32_t b_loc = b - m_half * kBaseBlocks;
    const std::uint32_t m_base = m_half * kSplitAttnRowChunk;
    if (m_base >= rows) return;
    const std::uint32_t local_rows = min(rows - m_base, kSplitAttnRowChunk);

    const std::uint32_t kvh = b_loc / (2u * kSplitAttnSplits);
    const std::uint32_t rem = b_loc - kvh * (2u * kSplitAttnSplits);
    const std::uint32_t q_half = rem / kSplitAttnSplits;
    const std::uint32_t split = rem - q_half * kSplitAttnSplits;
    const std::uint32_t qh = kvh * kSplitQPerKv + q_half * 8u + wave;

    const std::uint32_t d0 = lane * 4u;
    std::uint32_t min_pos_any = 0u;
    std::uint32_t max_vis_tokens = 0u;
    load_attn_minmax(d, l, rows, min_pos_any, max_vis_tokens);
    const std::uint32_t total_vis_pages = (max_vis_tokens + kPageTokens - 1u) / kPageTokens;
    const std::uint32_t sink_p = d.sparse_sink_pages;
    const std::uint32_t local_begin = total_vis_pages - d.sparse_local_pages;
    const std::uint32_t prot_total = sink_p + d.sparse_local_pages;

    const std::uint32_t slot = static_cast<std::uint32_t>(d.slots[0]);
    const std::uint32_t* table =
        d.table.block_tables + static_cast<std::size_t>(slot) * d.table.block_table_stride;
    const std::uint32_t max_pages = kIsRotG4 ? d.kv_rotg4.num_pages : d.kv_bf16.num_pages;

    float ov[kSplitAttnRowChunk][4];
    float m_cur[kSplitAttnRowChunk];
    float l_cur[kSplitAttnRowChunk];
    #pragma unroll
    for (std::uint32_t lm = 0u; lm < kSplitAttnRowChunk; ++lm) {
        m_cur[lm] = -1e30f;
        l_cur[lm] = 0.0f;
        ov[lm][0] = 0.0f;
        ov[lm][1] = 0.0f;
        ov[lm][2] = 0.0f;
        ov[lm][3] = 0.0f;
    }

    __shared__ float k_lds[kPageTokens][kSplitHeadDim];
    __shared__ float v_lds[kPageTokens][kSplitHeadDim];
    const float sm_scale_log2 = d.sm_scale * kLog2E;

    for (std::uint32_t pi = split; pi < prot_total; pi += kSplitAttnSplits) {
        const std::uint32_t lp = (pi < sink_p) ? pi : (local_begin + (pi - sink_p));
        const std::uint32_t phys = static_cast<std::uint32_t>(table[lp]);
        if (phys >= max_pages) {
            if (t == 0u && d.error_word != nullptr) atomicOr(d.error_word, 1u);
            break;
        }
        load_page_to_lds<kIsRotG4, kKBits>(
            d, lidx, phys, lp * kPageTokens, min_pos_any, max_vis_tokens, kvh, k_lds, v_lds);
        attend_page_regs<kIsRotG4>(
            d, w, l.sliding_window, qh, lp * kPageTokens, m_base, local_rows,
            sm_scale_log2, k_lds, v_lds, m_cur, l_cur, ov);
    }

    #pragma unroll
    for (std::uint32_t lm = 0u; lm < kSplitAttnRowChunk; ++lm) {
        if (lm < local_rows) {
            const std::uint32_t m = m_base + lm;
            if (l_cur[lm] > 0.0f) {
                *reinterpret_cast<float4*>(&w.attn_out_part[m][qh][split][d0]) =
                    make_float4(ov[lm][0], ov[lm][1], ov[lm][2], ov[lm][3]);
            }
            if (lane == 0u) {
                w.attn_m_part[m][qh][split] = m_cur[lm];
                w.attn_l_part[m][qh][split] = l_cur[lm];
            }
        }
    }

    if (lane == 0u) {
        const std::uint32_t g_loc = q_half * 8u + wave;
        float lse_best = -1e30f;
        #pragma unroll
        for (std::uint32_t lm = 0u; lm < kSplitAttnRowChunk; ++lm) {
            if (lm < local_rows && l_cur[lm] > 0.0f && m_cur[lm] > -1e29f) {
                lse_best = fmaxf(lse_best, m_cur[lm] + log2f(l_cur[lm]));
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
}

template <bool kIsRotG4, std::uint32_t kKBits>
__device__ void attn_split_impl(const MuseSplitLayerNodeArgs* na) {
    const MuseSplitDynamicArgs& d = *na->dyn;
    prof_mark(d, 3u);
    MuseSplitWorkspace& w = *d.workspace;
    const std::uint32_t rows = d.rows;
    const std::uint32_t lidx = na->layer_idx;
    const MuseGlimmerLayerDesc& l = d.layers[lidx];
    const std::uint32_t b = blockIdx.x;
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;

    constexpr std::uint32_t kBaseBlocks = 2u * 2u * kSplitAttnSplits;
    const std::uint32_t m_half = b / kBaseBlocks;
    const std::uint32_t b_loc = b - m_half * kBaseBlocks;
    const std::uint32_t m_base = m_half * kSplitAttnRowChunk;
    if (m_base >= rows) return;
    const std::uint32_t local_rows = min(rows - m_base, kSplitAttnRowChunk);

    const std::uint32_t kvh = b_loc / (2u * kSplitAttnSplits);
    const std::uint32_t rem = b_loc - kvh * (2u * kSplitAttnSplits);
    const std::uint32_t q_half = rem / kSplitAttnSplits;
    const std::uint32_t split = rem - q_half * kSplitAttnSplits;
    const std::uint32_t qh = kvh * kSplitQPerKv + q_half * 8u + wave;

    std::uint32_t min_pos_any = 0u;
    std::uint32_t max_vis_tokens = 0u;
    load_attn_minmax(d, l, rows, min_pos_any, max_vis_tokens);
    const std::uint32_t total_vis_pages = (max_vis_tokens + kPageTokens - 1u) / kPageTokens;
    const std::uint32_t first_page = min_pos_any / kPageTokens;
    const std::uint32_t vis_pages_span = total_vis_pages - first_page;

    const std::uint32_t slot = static_cast<std::uint32_t>(d.slots[0]);
    const std::uint32_t* table =
        d.table.block_tables + static_cast<std::size_t>(slot) * d.table.block_table_stride;
    const std::uint32_t max_pages = kIsRotG4 ? d.kv_rotg4.num_pages : d.kv_bf16.num_pages;

    __shared__ float k_lds[kPageTokens][kSplitHeadDim];
    __shared__ float v_lds[kPageTokens][kSplitHeadDim];

    const std::uint32_t d0 = lane * 4u;
    const float sm_scale_log2 = d.sm_scale * kLog2E;
    const bool use_sp = (l.sliding_window == 0u) && (w.layer_use_sparse != 0u);
    const std::uint32_t loop_count = use_sp ? min(w.ring_tail[kvh], kSplitRingCap) : vis_pages_span;
    if (split >= loop_count) {
        if (!use_sp && lane == 0u) {
            for (std::uint32_t lm = 0u; lm < local_rows; ++lm) {
                const std::uint32_t m = m_base + lm;
                w.attn_m_part[m][qh][split] = -1e30f;
                w.attn_l_part[m][qh][split] = 0.0f;
            }
        }
        return;
    }

    float ov[kSplitAttnRowChunk][4];
    float m_cur[kSplitAttnRowChunk];
    float l_cur[kSplitAttnRowChunk];
    #pragma unroll
    for (std::uint32_t lm = 0u; lm < kSplitAttnRowChunk; ++lm) {
        if (use_sp && lm < local_rows) {
            const std::uint32_t m = m_base + lm;
            m_cur[lm] = w.attn_m_part[m][qh][split];
            l_cur[lm] = w.attn_l_part[m][qh][split];
            const float4 o4 = *reinterpret_cast<const float4*>(&w.attn_out_part[m][qh][split][d0]);
            ov[lm][0] = o4.x;
            ov[lm][1] = o4.y;
            ov[lm][2] = o4.z;
            ov[lm][3] = o4.w;
        } else {
            m_cur[lm] = -1e30f;
            l_cur[lm] = 0.0f;
            ov[lm][0] = 0.0f;
            ov[lm][1] = 0.0f;
            ov[lm][2] = 0.0f;
            ov[lm][3] = 0.0f;
        }
    }
    for (std::uint32_t idx = split; idx < loop_count; idx += kSplitAttnSplits) {
        const std::uint32_t lp = use_sp ? w.ring_pages[kvh][idx] : (first_page + idx);
        const std::uint32_t phys = static_cast<std::uint32_t>(table[lp]);
        if (phys >= max_pages) {
            if (t == 0u && d.error_word != nullptr) atomicOr(d.error_word, 1u);
            break;
        }
        load_page_to_lds<kIsRotG4, kKBits>(
            d, lidx, phys, lp * kPageTokens, min_pos_any, max_vis_tokens, kvh, k_lds, v_lds);
        attend_page_regs<kIsRotG4>(
            d, w, l.sliding_window, qh, lp * kPageTokens, m_base, local_rows,
            sm_scale_log2, k_lds, v_lds, m_cur, l_cur, ov);
    }
    #pragma unroll
    for (std::uint32_t lm = 0u; lm < kSplitAttnRowChunk; ++lm) {
        if (lm < local_rows) {
            const std::uint32_t m = m_base + lm;
            if (l_cur[lm] > 0.0f) {
                *reinterpret_cast<float4*>(&w.attn_out_part[m][qh][split][d0]) =
                    make_float4(ov[lm][0], ov[lm][1], ov[lm][2], ov[lm][3]);
            }
            if (lane == 0u) {
                w.attn_m_part[m][qh][split] = m_cur[lm];
                w.attn_l_part[m][qh][split] = l_cur[lm];
            }
        }
    }
}

}

extern "C" {

__global__ __launch_bounds__(512)
void shelf_muse_split_pre_attn_norm_q4(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    if (na->layer_idx == 0u) prof_mark(d, 0u);
    MuseSplitWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    const std::uint32_t lidx = na->layer_idx;
    if (m < d.rows) {
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        __shared__ alignas(16) bf16_t s_emb[kSplitHidden];
        __shared__ float partial[16];
        if (lidx == 0u) {
            if (m == 0u && t == 0u) {
                w.tail_risk_max = 0.0f;
                w.used_sparse_any = 0u;
                w.layer_use_sparse = 0u;
                w.rewind_flag = 0u;
                if (d.ctrl != nullptr) {
                    d.ctrl->consec_skips = 0u;
                    d.ctrl->used_sparse_this_step = 0u;
                    d.ctrl->used_ffn_skip_this_step = 0u;
                }
            }
            if (m == 0u && t < kSplitMaxLayers) {
                w.post_attn_done[t] = 0u;
                w.kv_centroid_done[t] = 0u;
            }
            const bool is_rewind = (d.ctrl != nullptr && d.ctrl->rewind_this_step != 0u);
            if (!is_rewind && d.use_fused_embed != 0u && d.token_ids != nullptr) {
                const std::int32_t raw_tok = d.token_ids[m];
                const std::int64_t rel = static_cast<std::int64_t>(raw_tok) - static_cast<std::int64_t>(d.embed_vocab_offset);
                const bool tok_ok = (rel >= 0 && static_cast<std::uint64_t>(rel) < static_cast<std::uint64_t>(d.embed_vocab));
                if (!tok_ok) {
                    if (t == 0u && d.error_word != nullptr) atomicOr(d.error_word, 1u);
                    for (std::uint32_t i4 = t; i4 < kSplitHidden / 4u; i4 += 512u) {
                        *reinterpret_cast<uint2*>(s_emb + i4 * 4u) = make_uint2(0u, 0u);
                    }
                } else if (d.embed_bf16 != nullptr) {
                    const bf16_t* erow = d.embed_bf16 + static_cast<std::size_t>(rel) * kSplitHidden;
                    for (std::uint32_t i4 = t; i4 < kSplitHidden / 4u; i4 += 512u) {
                        *reinterpret_cast<uint2*>(s_emb + i4 * 4u) = *reinterpret_cast<const uint2*>(erow + i4 * 4u);
                    }
                } else if (d.embed_i8_codes != nullptr && d.embed_i8_scales != nullptr) {
                    const std::int8_t* crow = d.embed_i8_codes + static_cast<std::size_t>(rel) * kSplitHidden;
                    const std::uint16_t* srow = d.embed_i8_scales + static_cast<std::size_t>(rel) * (kSplitHidden >> 5u);
                    for (std::uint32_t i4 = t; i4 < kSplitHidden / 4u; i4 += 512u) {
                        const std::uint32_t i = i4 * 4u;
                        const std::uint32_t cw = *reinterpret_cast<const std::uint32_t*>(crow + i);
                        const float sc = f16_bits_to_f32(srow[i >> 5u]);
                        const std::int8_t b0 = static_cast<std::int8_t>(cw & 0xFFu);
                        const std::int8_t b1 = static_cast<std::int8_t>((cw >> 8u) & 0xFFu);
                        const std::int8_t b2 = static_cast<std::int8_t>((cw >> 16u) & 0xFFu);
                        const std::int8_t b3 = static_cast<std::int8_t>((cw >> 24u) & 0xFFu);
                        const uint2 out2 = make_uint2(
                            static_cast<std::uint32_t>(to_bf16(static_cast<float>(b0) * sc).data) |
                                (static_cast<std::uint32_t>(to_bf16(static_cast<float>(b1) * sc).data) << 16u),
                            static_cast<std::uint32_t>(to_bf16(static_cast<float>(b2) * sc).data) |
                                (static_cast<std::uint32_t>(to_bf16(static_cast<float>(b3) * sc).data) << 16u));
                        *reinterpret_cast<uint2*>(s_emb + i) = out2;
                    }
                }
                __syncthreads();
                const float inv_emb = inverse_rms_hidden_cta<512u>(s_emb, d.rms_norm_eps, partial);
                for (std::uint32_t i4 = t; i4 < kSplitHidden / 4u; i4 += 512u) {
                    const std::uint32_t i = i4 * 4u;
                    const uint2 eraw = *reinterpret_cast<const uint2*>(s_emb + i);
                    const uint2 out2 = make_uint2(
                        static_cast<std::uint32_t>(to_bf16(bf16_bits_to_f32(static_cast<std::uint16_t>(eraw.x & 0xFFFFu)) * inv_emb).data) |
                            (static_cast<std::uint32_t>(to_bf16(bf16_bits_to_f32(static_cast<std::uint16_t>(eraw.x >> 16u)) * inv_emb).data) << 16u),
                        static_cast<std::uint32_t>(to_bf16(bf16_bits_to_f32(static_cast<std::uint16_t>(eraw.y & 0xFFFFu)) * inv_emb).data) |
                            (static_cast<std::uint32_t>(to_bf16(bf16_bits_to_f32(static_cast<std::uint16_t>(eraw.y >> 16u)) * inv_emb).data) << 16u));
                    *reinterpret_cast<uint2*>(w.hidden[m] + i) = out2;
                    *reinterpret_cast<uint2*>(w.input_saved[m] + i) = out2;
                    *reinterpret_cast<uint2*>(s_emb + i) = out2;
                }
            } else {
                const bf16_t* src = is_rewind
                    ? w.input_saved[m]
                    : (d.input + static_cast<std::size_t>(m) * kSplitHidden);
                for (std::uint32_t i4 = t; i4 < kSplitHidden / 4u; i4 += 512u) {
                    const std::uint32_t i = i4 * 4u;
                    const uint2 v = *reinterpret_cast<const uint2*>(src + i);
                    *reinterpret_cast<uint2*>(w.hidden[m] + i) = v;
                    *reinterpret_cast<uint2*>(s_emb + i) = v;
                    if (!is_rewind) *reinterpret_cast<uint2*>(w.input_saved[m] + i) = v;
                }
            }
            __syncthreads();
        } else {
            for (std::uint32_t i4 = t; i4 < kSplitHidden / 4u; i4 += 512u) {
                const std::uint32_t i = i4 * 4u;
                *reinterpret_cast<uint2*>(s_emb + i) = *reinterpret_cast<const uint2*>(w.hidden[m] + i);
            }
            __syncthreads();
        }
        const MuseGlimmerLayerDesc& l = d.layers[lidx];
        const float inv = inverse_rms_hidden_cta<512u>(s_emb, d.rms_norm_eps, partial);
        constexpr std::uint32_t kGroups = kSplitHidden / 128u;
        for (std::uint32_t g = wave; g < kGroups; g += 16u) {
            const std::uint32_t base = g * 128u + lane * 4u;
            const uint2 hraw = *reinterpret_cast<const uint2*>(s_emb + base);
            const uint2 wraw = *reinterpret_cast<const uint2*>(l.input_layernorm + base);
            const float x0 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.x & 0xFFFFu)) * inv) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.x & 0xFFFFu)))));
            const float x1 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.x >> 16u)) * inv) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.x >> 16u)))));
            const float x2 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.y & 0xFFFFu)) * inv) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.y & 0xFFFFu)))));
            const float x3 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.y >> 16u)) * inv) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.y >> 16u)))));
            #pragma unroll
            for (std::uint32_t p = 0u; p < 4u; ++p) {
                quant_group_from_f32_warp(x0, x1, x2, x3, l.suh[p], &w.codes[p][g][0][0][0][0], &w.scales[p][g][m], g, m, lane);
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128)
void shelf_muse_split_gemm5_qkv(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    prof_mark(d, 1u);
    MuseSplitWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t split = blockIdx.x / 72u;
    const std::uint32_t blk = blockIdx.x - split * 72u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt_g = blk * 4u + wave;

    std::uint32_t p_idx = kMuseQ;
    std::uint32_t nt = nt_g;
    std::uint32_t out_col = nt_g * 16u;
    if (nt_g >= 272u) {
        p_idx = kMuseV;
        nt = nt_g - 272u;
        out_col = kSplitQuery + kSplitKv + nt * 16u;
    } else if (nt_g >= 256u) {
        p_idx = kMuseK;
        nt = nt_g - 256u;
        out_col = kSplitQuery + nt * 16u;
    }
    constexpr std::uint32_t kGroups = kSplitHidden / 128u;
    constexpr std::uint32_t kPerSplit = (kGroups + kSplitQkvSplits - 1u) / kSplitQkvSplits;
    const std::uint32_t kc0 = split * kPerSplit;
    const std::uint32_t kc1 = min(kGroups, kc0 + kPerSplit);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[p_idx]);
    const std::int8_t* codes = &w.codes[p_idx][0][0][0][0][0];
    const float* scales = &w.scales[p_idx][0][0];
    float* out = &w.accum_qkv[split][0][0];
    if (l.bits[p_idx] == 4u) {
        detail::exl3_wmma_wave_m16_packed<4u>(
            trellis, codes, scales, out, kSplitQkvTotal, out_col, d.rows, kSplitHidden, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m16_packed<5u>(
            trellis, codes, scales, out, kSplitQkvTotal, out_col, d.rows, kSplitHidden, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128)
void shelf_muse_split_gemm5_gate(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    MuseSplitWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t split = blockIdx.x / 64u;
    const std::uint32_t blk = blockIdx.x - split * 64u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt = blk * 4u + wave;
    constexpr std::uint32_t kGroups = kSplitHidden / 128u;
    constexpr std::uint32_t kPerSplit = (kGroups + kSplitGateSplits - 1u) / kSplitGateSplits;
    const std::uint32_t kc0 = split * kPerSplit;
    const std::uint32_t kc1 = min(kGroups, kc0 + kPerSplit);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[kMuseAttnGate]);
    const std::int8_t* codes = &w.codes[kMuseAttnGate][0][0][0][0][0];
    const float* scales = &w.scales[kMuseAttnGate][0][0];
    float* out = &w.accum_gate[split][0][0];
    if (l.bits[kMuseAttnGate] == 4u) {
        detail::exl3_wmma_wave_m16_packed<4u>(
            trellis, codes, scales, out, kSplitQuery, nt * 16u, d.rows, kSplitHidden, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m16_packed<5u>(
            trellis, codes, scales, out, kSplitQuery, nt * 16u, d.rows, kSplitHidden, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_qkv_rot_append_k5(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    qkv_rot_append_impl<true, 5u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_qkv_rot_append_k4(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    qkv_rot_append_impl<true, 4u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_qkv_rot_append_bf16(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    qkv_rot_append_impl<false, 4u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_sparse_prot_k5(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    sparse_prot_impl<true, 5u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_sparse_prot_k4(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    sparse_prot_impl<true, 4u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_sparse_prot_bf16(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    sparse_prot_impl<false, 4u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_sparse_score(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    MuseSplitWorkspace& w = *d.workspace;
    if (w.layer_use_sparse != 0u) {
        const std::uint32_t rows = d.rows;
        const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
        const std::uint32_t b = blockIdx.x;
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        const std::uint32_t kvh = b / (2u * kSplitAttnSplits);
        const std::uint32_t local_b = b - kvh * (2u * kSplitAttnSplits);
        const std::uint32_t stride_waves = 2u * kSplitAttnSplits * 8u;

        const std::uint32_t max_vis = load_max_vis_tokens(d, rows);
        const std::uint32_t total_vis_pages = (max_vis + kPageTokens - 1u) / kPageTokens;
        const std::uint32_t sink_p = d.sparse_sink_pages;
        const std::uint32_t local_begin = total_vis_pages - d.sparse_local_pages;
        const std::uint32_t far_cnt = local_begin - sink_p;
        const float eps = fmaxf(d.sparse_top_p_eps, 1e-5f);
        const float floor_margin = -log2f(static_cast<float>(far_cnt) * 16.0f / eps);
        const float scale_log2 = d.sm_scale * kLog2E;
        const std::uint32_t d0 = lane * 4u;
        const std::uint32_t slot = static_cast<std::uint32_t>(d.slots[0]);
        const std::uint32_t* table =
            d.table.block_tables + static_cast<std::size_t>(slot) * d.table.block_table_stride;

        __shared__ float s_lse[kSplitQPerKv];
        __shared__ float red_f[8];
        __shared__ std::uint32_t red_u[8];
        if (t < kSplitQPerKv) s_lse[t] = w.base_lse[kvh][t];
        __syncthreads();

        float local_hi = -1e30f;
        std::uint32_t local_pass = 0u;
        for (std::uint32_t fi = local_b * 8u + wave; fi < far_cnt; fi += stride_waves) {
            const std::uint32_t lp = sink_p + fi;
            const std::uint32_t phys = static_cast<std::uint32_t>(table[lp]);
            float max_margin = -1e30f;
            if (phys < d.sparse_kv_num_pages) {
                const std::size_t h_idx =
                    (static_cast<std::size_t>(l.global_layer_index) * d.sparse_kv_num_pages + phys) *
                        kSplitKvHeads + kvh;
                const std::size_t k_off = h_idx * kSplitHeadDim + d0;
                const float rad_term = kSqrt128 * d.sparse_k_radius[h_idx];
                float km[4];
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) km[e] = load_bf16(d.sparse_k_centroid, k_off + e);
                for (std::uint32_t m = 0u; m < rows; ++m) {
                    const bf16_t* qm = w.q_ready[m] + kvh * kSplitQPerKv * kSplitHeadDim;
                    for (std::uint32_t g = 0u; g < kSplitQPerKv; ++g) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (std::uint32_t e = 0u; e < 4u; ++e) {
                            dot += load_bf16(qm, g * kSplitHeadDim + d0 + e) * km[e];
                        }
                        const float upper_log2 = (device::wave32_sum(dot) + rad_term) * scale_log2;
                        max_margin = fmaxf(max_margin, upper_log2 - s_lse[g]);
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
            red_f[wave] = local_hi;
            red_u[wave] = local_pass;
        }
        __syncthreads();
        if (t == 0u) {
            float cta_hi = -1e30f;
            std::uint32_t cta_pass = 0u;
            for (std::uint32_t wv = 0u; wv < 8u; ++wv) {
                cta_hi = fmaxf(cta_hi, red_f[wv]);
                cta_pass += red_u[wv];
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
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_sparse_select(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    MuseSplitWorkspace& w = *d.workspace;
    if (w.layer_use_sparse != 0u) {
        const std::uint32_t kvh = blockIdx.x;
        if (kvh < kSplitKvHeads) {
            const std::uint32_t t = threadIdx.x;
            const std::uint32_t wave = t >> 5u;
            const std::uint32_t lane = t & 31u;
            const std::uint32_t max_vis = load_max_vis_tokens(d, d.rows);
            const std::uint32_t total_vis_pages = (max_vis + kPageTokens - 1u) / kPageTokens;
            const std::uint32_t sink_p = d.sparse_sink_pages;
            const std::uint32_t local_begin = total_vis_pages - d.sparse_local_pages;
            const std::uint32_t far_cnt = local_begin - sink_p;
            const std::uint32_t scaled_cap =
                (d.sparse_topk_auto_scale != 0u)
                    ? max(d.sparse_topk_max_pages, far_cnt >> 5u)
                    : d.sparse_topk_max_pages;
            const std::uint32_t ring_cap_eff = min(kSplitRingCap, scaled_cap);
            const float eps = fmaxf(d.sparse_top_p_eps, 1e-5f);
            const float floor_margin = -log2f(static_cast<float>(far_cnt) * 16.0f / eps);

            __shared__ std::uint32_t red_u[8];
            __shared__ float red_f[8];
            __shared__ float s_tau;

            float lo_t = floor_margin;
            float hi_t = fmaxf(w.ctrl_hi[kvh], floor_margin);
            const std::uint32_t total_pass = w.ctrl_pass[kvh];
            if (t == 0u) s_tau = floor_margin;
            __syncthreads();

            if (total_pass > ring_cap_eff) {
                for (std::uint32_t it = 0u; it < 16u; ++it) {
                    const float mid = 0.5f * (lo_t + hi_t);
                    std::uint32_t cnt = 0u;
                    for (std::uint32_t fi = t; fi < far_cnt; fi += 256u) {
                        if (w.ctrl_scores[kvh][fi] >= mid) ++cnt;
                    }
                    const std::uint32_t wcnt = static_cast<std::uint32_t>(device::wave32_sum(static_cast<float>(cnt)));
                    if (lane == 0u) red_u[wave] = wcnt;
                    __syncthreads();
                    if (t == 0u) {
                        std::uint32_t tot = 0u;
                        for (std::uint32_t wv = 0u; wv < 8u; ++wv) tot += red_u[wv];
                        red_u[0] = tot;
                    }
                    __syncthreads();
                    if (red_u[0] > ring_cap_eff) lo_t = mid;
                    else hi_t = mid;
                }
                if (t == 0u) s_tau = hi_t;
                __syncthreads();
            }

            const float tau = s_tau;
            float rej_max = -1e30f;
            for (std::uint32_t fi = t; fi < far_cnt; fi += 256u) {
                const float sc = w.ctrl_scores[kvh][fi];
                if (sc >= tau) {
                    const std::uint32_t idx = atomicAdd(&w.ring_tail[kvh], 1u);
                    if (idx < ring_cap_eff) w.ring_pages[kvh][idx] = sink_p + fi;
                } else {
                    rej_max = fmaxf(rej_max, sc);
                }
            }
            const float w_rej = device::wave32_max(rej_max);
            if (lane == 0u) red_f[wave] = w_rej;
            __syncthreads();
            if (t == 0u) {
                if (w.ring_tail[kvh] > ring_cap_eff) w.ring_tail[kvh] = ring_cap_eff;
                float rmax = -1e30f;
                for (std::uint32_t wv = 0u; wv < 8u; ++wv) rmax = fmaxf(rmax, red_f[wv]);
                if (rmax > -1e29f) {
                    const float risk = device::fast_exp2_f32(fminf(rmax, 20.0f));
                    int* rk_int = reinterpret_cast<int*>(&w.tail_risk_max);
                    int cur = __scoped_atomic_load_n(rk_int, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    while (__int_as_float(cur) < risk) {
                        const int desired = __float_as_int(risk);
                        if (__scoped_atomic_compare_exchange_n(
                                rk_int, &cur, desired, true, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_DEVICE)) {
                            break;
                        }
                    }
                }
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_attn_split_k5(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    attn_split_impl<true, 5u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_attn_split_k4(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    attn_split_impl<true, 4u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_attn_split_bf16(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    attn_split_impl<false, 4u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_attn_reduce_gate_q(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    prof_mark(d, 4u);
    MuseSplitWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x >> 2u;
    const std::uint32_t qblk = blockIdx.x & 3u;
    if (m < d.rows) {
        const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
        const std::uint32_t wave = threadIdx.x >> 5u;
        const std::uint32_t lane = threadIdx.x & 31u;
        const std::uint32_t qh = qblk * 8u + wave;
        const std::uint32_t d0 = lane * 4u;

        float m_max = -1e30f;
        for (std::uint32_t s = 0u; s < kSplitAttnSplits; ++s) {
            m_max = fmaxf(m_max, w.attn_m_part[m][qh][s]);
        }
        float sum_l = 0.0f;
        float out_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (std::uint32_t s = 0u; s < kSplitAttnSplits; ++s) {
            const float ms = w.attn_m_part[m][qh][s];
            const float ls = w.attn_l_part[m][qh][s];
            if (ls > 0.0f && ms > -1e29f) {
                const float sc = (ms == m_max) ? 1.0f : device::fast_exp2_f32(ms - m_max);
                sum_l += ls * sc;
                const float4 ov = *reinterpret_cast<const float4*>(&w.attn_out_part[m][qh][s][d0]);
                out_v[0] += ov.x * sc;
                out_v[1] += ov.y * sc;
                out_v[2] += ov.z * sc;
                out_v[3] += ov.w * sc;
            }
        }
        const float inv_l = sum_l > 0.0f ? (1.0f / sum_l) : 0.0f;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) out_v[e] *= inv_l;
        if (d.kv_is_rotg4 != 0u) {
            shelf::kernel::detail::rotg4::wht128_warp(out_v, lane);
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                out_v[e] *= shelf::kernel::detail::rotg4::sign_of(
                    d0 + e, shelf::kernel::detail::rotg4::kSaltVO);
            }
        }

        const std::uint32_t gcol = qh * kSplitHeadDim + d0;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        #pragma unroll
        for (std::uint32_t sp = 0u; sp < kSplitGateSplits; ++sp) {
            const float4 y = *reinterpret_cast<const float4*>(&w.accum_gate[sp][m][gcol]);
            g0 += y.x;
            g1 += y.y;
            g2 += y.z;
            g3 += y.w;
        }
        fwht128(g0, g1, g2, g3, lane);
        const std::uint16_t* gsvh = l.svh[kMuseAttnGate];
        const float gv0 = bf16_to_f32(to_bf16((g0 * kInvSqrt128) * f16_bits_to_f32(gsvh[gcol + 0u])));
        const float gv1 = bf16_to_f32(to_bf16((g1 * kInvSqrt128) * f16_bits_to_f32(gsvh[gcol + 1u])));
        const float gv2 = bf16_to_f32(to_bf16((g2 * kInvSqrt128) * f16_bits_to_f32(gsvh[gcol + 2u])));
        const float gv3 = bf16_to_f32(to_bf16((g3 * kInvSqrt128) * f16_bits_to_f32(gsvh[gcol + 3u])));

        const float c0 = bf16_to_f32(to_bf16(out_v[0] * (1.0f / (1.0f + __expf(-gv0)))));
        const float c1 = bf16_to_f32(to_bf16(out_v[1] * (1.0f / (1.0f + __expf(-gv1)))));
        const float c2 = bf16_to_f32(to_bf16(out_v[2] * (1.0f / (1.0f + __expf(-gv2)))));
        const float c3 = bf16_to_f32(to_bf16(out_v[3] * (1.0f / (1.0f + __expf(-gv3)))));

        quant_group_from_f32_warp(c0, c1, c2, c3, l.suh[kMuseO], &w.codes[0][qh][0][0][0][0], &w.scales[0][qh][m], qh, m, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128)
void shelf_muse_split_gemm5_o(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    prof_mark(d, 5u);
    MuseSplitWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t split = blockIdx.x / 104u;
    const std::uint32_t blk = blockIdx.x - split * 104u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt = blk * 4u + wave;
    constexpr std::uint32_t kGroups = kSplitQuery / 128u;
    constexpr std::uint32_t kPerSplit = (kGroups + kSplitOSplits - 1u) / kSplitOSplits;
    const std::uint32_t kc0 = split * kPerSplit;
    const std::uint32_t kc1 = min(kGroups, kc0 + kPerSplit);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[kMuseO]);
    const std::int8_t* codes = &w.codes[0][0][0][0][0][0];
    const float* scales = &w.scales[0][0][0];
    float* out = &w.accum_o[split][0][0];
    if (l.bits[kMuseO] == 4u) {
        detail::exl3_wmma_wave_m16_packed<4u>(
            trellis, codes, scales, out, kSplitHidden, nt * 16u, d.rows, kSplitQuery, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m16_packed<5u>(
            trellis, codes, scales, out, kSplitHidden, nt * 16u, d.rows, kSplitQuery, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_post_attn_res_gate(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    MuseSplitWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    const std::uint32_t rows = d.rows;
    if (m < rows) {
        const std::uint32_t lidx = na->layer_idx;
        const MuseGlimmerLayerDesc& l = d.layers[lidx];
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        constexpr std::uint32_t kGroups = kSplitHidden / 128u;

        __shared__ alignas(16) bf16_t s_norm[kSplitHidden];
        __shared__ float partial[8];
        __shared__ float s_h_sq[8];
        __shared__ float s_a_sq[8];

        for (std::uint32_t g = wave; g < kGroups; g += 8u) {
            const std::uint32_t col = g * 128u + lane * 4u;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (std::uint32_t sp = 0u; sp < kSplitOSplits; ++sp) {
                const float4 y = *reinterpret_cast<const float4*>(&w.accum_o[sp][m][col]);
                v0 += y.x;
                v1 += y.y;
                v2 += y.z;
                v3 += y.w;
            }
            fwht128(v0, v1, v2, v3, lane);
            const std::uint16_t* svh = l.svh[kMuseO];
            s_norm[col + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh[col + 0u]));
            s_norm[col + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh[col + 1u]));
            s_norm[col + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh[col + 2u]));
            s_norm[col + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh[col + 3u]));
        }
        __syncthreads();
        const float inv = inverse_rms_hidden_cta(s_norm, d.post_norm_eps, partial);
        float h_sq = 0.0f;
        float a_sq = 0.0f;
        for (std::uint32_t i = t; i < kSplitHidden; i += 256u) {
            const float hv = load_bf16(w.hidden[m], i);
            const float n = (load_bf16(s_norm, i) * inv) * (1.0f + load_bf16(l.post_attention_layernorm, i));
            const float av = bf16_to_f32(to_bf16(n));
            w.hidden[m][i] = to_bf16(hv + av);
            h_sq += hv * hv;
            a_sq += av * av;
        }
        const float wh = device::wave32_sum(h_sq);
        const float wa = device::wave32_sum(a_sq);
        if (lane == 0u) {
            s_h_sq[wave] = wh;
            s_a_sq[wave] = wa;
        }
        __syncthreads();
        if (t == 0u) {
            float th = 0.0f;
            float ta = 0.0f;
            for (std::uint32_t wv = 0u; wv < 8u; ++wv) {
                th += s_h_sq[wv];
                ta += s_a_sq[wv];
            }
            w.post_attn_row_rho[m] = sqrtf(ta / (th + 1e-12f));
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            const std::uint32_t done = __scoped_atomic_fetch_add(
                &w.post_attn_done[lidx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) + 1u;
            if (done == rows) {
                w.post_attn_done[lidx] = 0u;
                float max_rho = 0.0f;
                for (std::uint32_t rm = 0u; rm < rows; ++rm) {
                    max_rho = fmaxf(max_rho, w.post_attn_row_rho[rm]);
                }
                std::uint32_t do_skip = 0u;
                auto* ctrl = d.ctrl;
                if (ctrl != nullptr) {
                    if (lidx < kSplitMaxLayers) {
                        ctrl->layer_rho_sum[lidx] += max_rho;
                        ctrl->layer_rho_cnt[lidx] += 1u;
                    }
                    const bool active =
                        (ctrl->ffn_skip_mode != kSplitFfnSkipOff) &&
                        (ctrl->ffn_skip_active != 0u) &&
                        (lidx >= ctrl->ffn_skip_min_layer) &&
                        (lidx <= ctrl->ffn_skip_max_layer) &&
                        !(ctrl->ffn_skip_protect_taps != 0u && na->tap_slot != 0xFFFFFFFFu) &&
                        (ctrl->consec_skips < ctrl->ffn_skip_max_consec);
                    if (active) {
                        if (ctrl->ffn_skip_mode == kSplitFfnSkipStatic) {
                            const std::uint32_t stride = ctrl->ffn_skip_stride > 0u ? ctrl->ffn_skip_stride : 1u;
                            if (((lidx - ctrl->ffn_skip_min_layer) % stride) == 0u) {
                                do_skip = 1u;
                            }
                        } else if (ctrl->ffn_skip_mode == kSplitFfnSkipDynamic) {
                            if (max_rho <= ctrl->ffn_skip_rho_thresh) {
                                do_skip = 1u;
                            }
                        }
                    }
                    if (do_skip != 0u) {
                        ctrl->consec_skips += 1u;
                        ctrl->used_ffn_skip_this_step = 1u;
                        ctrl->ffn_skipped_layers += 1u;
                        if (lidx < kSplitMaxLayers) ctrl->layer_skip_cnt[lidx] += 1u;
                    } else {
                        ctrl->consec_skips = 0u;
                        ctrl->ffn_executed_layers += 1u;
                    }
                }
                __scoped_atomic_store_n(&w.skip_ffn_flags[lidx], do_skip, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_pre_ff_norm_q2(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    MuseSplitWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    if (m < d.rows) {
        const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        __shared__ float partial[8];
        const float inv = inverse_rms_hidden_cta(w.hidden[m], d.rms_norm_eps, partial);
        constexpr std::uint32_t kGroups = kSplitHidden / 128u;
        for (std::uint32_t g = wave; g < kGroups; g += 8u) {
            const std::uint32_t base = g * 128u + lane * 4u;
            const uint2 hraw = *reinterpret_cast<const uint2*>(w.hidden[m] + base);
            const uint2 wraw = *reinterpret_cast<const uint2*>(l.pre_feedforward_layernorm + base);
            const float x0 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.x & 0xFFFFu)) * inv) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.x & 0xFFFFu)))));
            const float x1 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.x >> 16u)) * inv) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.x >> 16u)))));
            const float x2 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.y & 0xFFFFu)) * inv) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.y & 0xFFFFu)))));
            const float x3 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.y >> 16u)) * inv) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.y >> 16u)))));
            quant_group_from_f32_warp(x0, x1, x2, x3, l.suh[kMuseMlpGate], &w.codes[0][g][0][0][0][0], &w.scales[0][g][m], g, m, lane);
            quant_group_from_f32_warp(x0, x1, x2, x3, l.suh[kMuseMlpUp], &w.codes[1][g][0][0][0][0], &w.scales[1][g][m], g, m, lane);
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128)
void shelf_muse_split_gemm4_mlp_gu(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    prof_mark(d, 7u);
    MuseSplitWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t active_splits = kSplitMlpGuSplits;
    const std::uint32_t split = blockIdx.x / 624u;
    const std::uint32_t blk = blockIdx.x - split * 624u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt_g = blk * 4u + wave;
    constexpr std::uint32_t kHalfTiles = kSplitInter >> 4u;
    const bool is_up = nt_g >= kHalfTiles;
    const std::uint32_t p_idx = is_up ? kMuseMlpUp : kMuseMlpGate;
    const std::uint32_t nt = is_up ? (nt_g - kHalfTiles) : nt_g;
    const std::uint32_t c_idx = is_up ? 1u : 0u;
    const std::uint32_t out_col = nt_g * 16u;
    constexpr std::uint32_t kGroups = kSplitHidden / 128u;
    const std::uint32_t k_per_split = (kGroups + active_splits - 1u) / active_splits;
    const std::uint32_t kc0 = split * k_per_split;
    const std::uint32_t kc1 = min(kGroups, kc0 + k_per_split);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[p_idx]);
    const std::int8_t* codes = &w.codes[c_idx][0][0][0][0][0];
    const float* scales = &w.scales[c_idx][0][0];
    float* out = &w.accum_mlp_gu[split][0][0];
    if (l.bits[p_idx] == 4u) {
        detail::exl3_wmma_wave_m16_packed<4u>(
            trellis, codes, scales, out, kSplitInter * 2u, out_col, d.rows, kSplitHidden, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m16_packed<5u>(
            trellis, codes, scales, out, kSplitInter * 2u, out_col, d.rows, kSplitHidden, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_swiglu_quant(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    prof_mark(d, 8u);
    MuseSplitWorkspace& w = *d.workspace;
    constexpr std::uint32_t kCtasPerRow = 20u;
    const std::uint32_t m = blockIdx.x / kCtasPerRow;
    const std::uint32_t blk = blockIdx.x - m * kCtasPerRow;
    if (m < d.rows) {
        const std::uint32_t wave = threadIdx.x >> 5u;
        const std::uint32_t lane = threadIdx.x & 31u;
        const std::uint32_t g = blk * 8u + wave;
        constexpr std::uint32_t kGroups = kSplitInter / 128u;
        if (g < kGroups) {
            const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
            const std::uint32_t col = g * 128u + lane * 4u;
            const std::uint32_t active_splits = kSplitMlpGuSplits;
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            for (std::uint32_t sp = 0u; sp < active_splits; ++sp) {
                const float4 yg = *reinterpret_cast<const float4*>(&w.accum_mlp_gu[sp][m][col]);
                const float4 yu = *reinterpret_cast<const float4*>(&w.accum_mlp_gu[sp][m][kSplitInter + col]);
                g0 += yg.x;
                g1 += yg.y;
                g2 += yg.z;
                g3 += yg.w;
                u0 += yu.x;
                u1 += yu.y;
                u2 += yu.z;
                u3 += yu.w;
            }
            fwht128(g0, g1, g2, g3, lane);
            fwht128(u0, u1, u2, u3, lane);
            const std::uint16_t* gsvh = l.svh[kMuseMlpGate];
            const std::uint16_t* usvh = l.svh[kMuseMlpUp];
            auto act = [&](float gv, float uv, std::uint32_t c) -> float {
                const float gbf = bf16_to_f32(to_bf16((gv * kInvSqrt128) * f16_bits_to_f32(gsvh[c])));
                const float ubf = bf16_to_f32(to_bf16((uv * kInvSqrt128) * f16_bits_to_f32(usvh[c])));
                const float silu = gbf / (1.0f + __expf(-gbf));
                return silu * ubf;
            };
            const float s0 = act(g0, u0, col + 0u);
            const float s1 = act(g1, u1, col + 1u);
            const float s2 = act(g2, u2, col + 2u);
            const float s3 = act(g3, u3, col + 3u);
            quant_group_from_f32_warp(s0, s1, s2, s3, l.suh[kMuseMlpDown], &w.codes[0][g][0][0][0][0], &w.scales[0][g][m], g, m, lane);
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128)
void shelf_muse_split_gemm4_mlp_down(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    prof_mark(d, 9u);
    MuseSplitWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t split = blockIdx.x / 104u;
    const std::uint32_t blk = blockIdx.x - split * 104u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt = blk * 4u + wave;
    constexpr std::uint32_t kGroups = kSplitInter / 128u;
    constexpr std::uint32_t kPerSplit = (kGroups + kSplitMlpDownSplits - 1u) / kSplitMlpDownSplits;
    const std::uint32_t kc0 = split * kPerSplit;
    const std::uint32_t kc1 = min(kGroups, kc0 + kPerSplit);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[kMuseMlpDown]);
    const std::int8_t* codes = &w.codes[0][0][0][0][0][0];
    const float* scales = &w.scales[0][0][0];
    float* out = &w.accum_mlp_down[split][0][0];
    if (l.bits[kMuseMlpDown] == 4u) {
        detail::exl3_wmma_wave_m16_packed<4u>(
            trellis, codes, scales, out, kSplitHidden, nt * 16u, d.rows, kSplitInter, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m16_packed<5u>(
            trellis, codes, scales, out, kSplitHidden, nt * 16u, d.rows, kSplitInter, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_post_ff_norm_res(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    MuseSplitWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    if (m < d.rows) {
        const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        __shared__ alignas(16) bf16_t s_norm[kSplitHidden];
        __shared__ float partial[8];
        constexpr std::uint32_t kGroups = kSplitHidden / 128u;
        for (std::uint32_t g = wave; g < kGroups; g += 8u) {
            const std::uint32_t col = g * 128u + lane * 4u;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (std::uint32_t sp = 0u; sp < kSplitMlpDownSplits; ++sp) {
                const float4 y = *reinterpret_cast<const float4*>(&w.accum_mlp_down[sp][m][col]);
                v0 += y.x;
                v1 += y.y;
                v2 += y.z;
                v3 += y.w;
            }
            fwht128(v0, v1, v2, v3, lane);
            const std::uint16_t* svh = l.svh[kMuseMlpDown];
            s_norm[col + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh[col + 0u]));
            s_norm[col + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh[col + 1u]));
            s_norm[col + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh[col + 2u]));
            s_norm[col + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh[col + 3u]));
        }
        __syncthreads();
        const float inv = inverse_rms_hidden_cta(s_norm, d.post_norm_eps, partial);
        for (std::uint32_t i = t; i < kSplitHidden; i += 256u) {
            const float n = (load_bf16(s_norm, i) * inv) * (1.0f + load_bf16(l.post_feedforward_layernorm, i));
            w.hidden[m][i] = to_bf16(load_bf16(w.hidden[m], i) + bf16_to_f32(to_bf16(n)));
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_tap_copy(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    MuseSplitWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    const std::uint32_t tp = na->tap_slot;
    if (m < d.rows && tp < d.tap_count && d.tap_outputs[tp] != nullptr) {
        bf16_t* dst = d.tap_outputs[tp] + static_cast<std::size_t>(m) * kSplitHidden;
        for (std::uint32_t i = threadIdx.x; i < kSplitHidden; i += 256u) {
            dst[i] = w.hidden[m][i];
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_tail_prep(const MuseSplitDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *dp;
    MuseSplitWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;
    if (m < d.rows && d.output_hidden != nullptr) {
        bf16_t* dst = d.output_hidden + static_cast<std::size_t>(m) * kSplitHidden;
        for (std::uint32_t i = t; i < kSplitHidden; i += 256u) {
            dst[i] = w.hidden[m][i];
        }
    }
    if (d.run_lm_head != 0u && m < d.output_rows) {
        const std::uint32_t src_row =
            (d.output_indices != nullptr) ? static_cast<std::uint32_t>(d.output_indices[m]) : m;
        if (src_row < d.rows) {
            if (d.selected_out != nullptr) {
                bf16_t* sel = d.selected_out + static_cast<std::size_t>(m) * kSplitHidden;
                for (std::uint32_t i = t; i < kSplitHidden; i += 256u) {
                    sel[i] = w.hidden[src_row][i];
                }
            }
            __shared__ float partial[8];
            const float inv = inverse_rms_hidden_cta(w.hidden[src_row], d.rms_norm_eps, partial);
            constexpr std::uint32_t kGroups = kSplitHidden / 128u;
            for (std::uint32_t g = wave; g < kGroups; g += 8u) {
                const std::uint32_t base = g * 128u + lane * 4u;
                const uint2 hraw = *reinterpret_cast<const uint2*>(w.hidden[src_row] + base);
                const uint2 wraw = *reinterpret_cast<const uint2*>(d.final_norm_param + base);
                const float x0 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.x & 0xFFFFu)) * inv) * bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.x & 0xFFFFu))));
                const float x1 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.x >> 16u)) * inv) * bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.x >> 16u))));
                const float x2 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.y & 0xFFFFu)) * inv) * bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.y & 0xFFFFu))));
                const float x3 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.y >> 16u)) * inv) * bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.y >> 16u))));
                quant_group_from_f32_warp(x0, x1, x2, x3, d.lm_suh, &w.codes[0][g][0][0][0][0], &w.scales[0][g][m], g, m, lane, &w.lm_gbias[g][m]);
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_tail_lm_head6(const MuseSplitDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *dp;
    if (d.run_lm_head != 0u && d.output_rows > 0u) {
        prof_mark(d, 11u);
        MuseSplitWorkspace& w = *d.workspace;
        const std::uint32_t g = blockIdx.x;
        const std::uint32_t lm_groups = d.lm_head_rows >> 7u;
        if (g < lm_groups) {
            const std::uint32_t wave = threadIdx.x >> 5u;
            const std::uint32_t lane = threadIdx.x & 31u;
            const std::uint32_t nt = g * 8u + wave;
            const std::uint32_t rows = d.output_rows;
            constexpr std::uint32_t kGroups = kSplitHidden / 128u;

            __shared__ float s_y[kSplitMaxRows][128u];
            const auto* trellis = reinterpret_cast<const std::uint32_t*>(d.lm_trellis);
            const std::int8_t* codes = &w.codes[0][0][0][0][0][0];
            const float* scales = &w.scales[0][0][0];

            if (d.lm_bits == 6u) {
                detail::exl3_wmma_wave_m16_packed<6u>(
                    trellis, codes, scales, &s_y[0][0], 128u, wave * 16u, rows, kSplitHidden, nt, 0u, kGroups, lane);
            } else if (d.lm_bits == 5u) {
                detail::exl3_wmma_wave_m16_packed<5u>(
                    trellis, codes, scales, &s_y[0][0], 128u, wave * 16u, rows, kSplitHidden, nt, 0u, kGroups, lane);
            } else {
                detail::exl3_wmma_wave_m16_packed<4u>(
                    trellis, codes, scales, &s_y[0][0], 128u, wave * 16u, rows, kSplitHidden, nt, 0u, kGroups, lane);
            }
            __syncthreads();

            for (std::uint32_t m = wave; m < rows; m += 8u) {
                const std::uint32_t col_base = g * 128u + lane * 4u;
                const float4 y4 = *reinterpret_cast<const float4*>(&s_y[m][lane * 4u]);
                float v0 = y4.x, v1 = y4.y, v2 = y4.z, v3 = y4.w;
                fwht128(v0, v1, v2, v3, lane);
                const float sc_mul = kInvSqrt128 * d.output_multiplier;
                const float cap = d.final_logit_softcapping;
                const float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
                auto fin = [&](float v, std::uint32_t c) -> float {
                    float x = (v * sc_mul) * f16_bits_to_f32(d.lm_svh[c]);
                    if (cap > 0.0f) x = cap * tanhf(x * inv_cap);
                    return x;
                };
                const float l0 = fin(v0, col_base + 0u);
                const float l1 = fin(v1, col_base + 1u);
                const float l2 = fin(v2, col_base + 2u);
                const float l3 = fin(v3, col_base + 3u);
                if ((d.write_logits != 0u || d.write_refined_logits != 0u) && d.logits_out != nullptr) {
                    *reinterpret_cast<float4*>(
                        d.logits_out + static_cast<std::size_t>(m) * d.lm_head_rows + col_base) =
                        make_float4(l0, l1, l2, l3);
                }
                float b1 = -FLT_MAX;
                std::int32_t bi1 = 0;
                float b2 = -FLT_MAX;
                auto offer = [&](float val, std::uint32_t idx) {
                    if (idx >= d.vocab_size) return;
                    if (val > b1) {
                        b2 = b1;
                        b1 = val;
                        bi1 = static_cast<std::int32_t>(idx);
                    } else if (val > b2) {
                        b2 = val;
                    }
                };
                offer(l0, col_base + 0u);
                offer(l1, col_base + 1u);
                offer(l2, col_base + 2u);
                offer(l3, col_base + 3u);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float o1 = __shfl_xor(b1, off);
                    const std::int32_t oi1 = __shfl_xor(bi1, off);
                    const float o2 = __shfl_xor(b2, off);
                    if (o1 > b1 || (o1 == b1 && oi1 < bi1)) {
                        b2 = fmaxf(b1, o2);
                        b1 = o1;
                        bi1 = oi1;
                    } else if (o1 > b2) {
                        b2 = o1;
                    }
                }
                if (lane == 0u) {
                    w.lm_top1_val[m][g] = b1;
                    w.lm_top1_id[m][g] = bi1;
                    w.lm_top2_val[m][g] = b2;
                }
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_tail_sample_rewind(const MuseSplitDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *dp;
    prof_mark(d, 13u);
    MuseSplitWorkspace& w = *d.workspace;
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;

    __shared__ float s_margin[kSplitMaxRows];
    if (t < kSplitMaxRows) s_margin[t] = 100.0f;
    __syncthreads();

    if (d.run_lm_head != 0u && d.output_rows > 0u) {
        const std::uint32_t lm_groups =
            (d.use_head_screen != 0u)
                ? min(w.hs_unique_count, d.hs_max_unique)
                : (d.lm_head_rows >> 7u);
        for (std::uint32_t m = wave; m < d.output_rows; m += 8u) {
            float b1 = -FLT_MAX;
            std::int32_t bi1 = 0;
            float b2 = -FLT_MAX;
            for (std::uint32_t g = lane; g < lm_groups; g += 32u) {
                const float v1 = w.lm_top1_val[m][g];
                const std::int32_t i1 = w.lm_top1_id[m][g];
                const float v2 = w.lm_top2_val[m][g];
                if (v1 > b1 || (v1 == b1 && i1 < bi1)) {
                    b2 = fmaxf(b1, v2);
                    b1 = v1;
                    bi1 = i1;
                } else if (v1 > b2) {
                    b2 = v1;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float o1 = __shfl_xor(b1, off);
                const std::int32_t oi1 = __shfl_xor(bi1, off);
                const float o2 = __shfl_xor(b2, off);
                if (o1 > b1 || (o1 == b1 && oi1 < bi1)) {
                    b2 = fmaxf(b1, o2);
                    b1 = o1;
                    bi1 = oi1;
                } else if (o1 > b2) {
                    b2 = o1;
                }
            }
            if (lane == 0u) {
                if (d.stochastic_enabled == 0u && d.write_sampled != 0u && d.sampled_out != nullptr) {
                    d.sampled_out[m] = bi1;
                }
                s_margin[m] = (b2 > -1e29f) ? (b1 - b2) : 100.0f;
            }
        }
    }
    __syncthreads();

    if (t == 0u) {
        std::uint32_t do_rewind = 0u;
        auto* ctrl = d.ctrl;
        if (ctrl != nullptr) {
            float min_margin = 100.0f;
            if (d.output_rows > 0u) {
                min_margin = s_margin[0];
                if (d.output_rows == 1u) {
                    min_margin = s_margin[0];
                } else if (ctrl->ffn_skip_mode == kSplitFfnSkipOff) {
                    for (std::uint32_t m = 1u; m < d.output_rows && m < kSplitMaxRows; ++m) {
                        min_margin = fminf(min_margin, s_margin[m]);
                    }
                }
            }
            const float tail_risk = w.tail_risk_max;
            ctrl->last_tail_risk = tail_risk;
            ctrl->last_min_margin = min_margin;
            ctrl->used_sparse_this_step = w.used_sparse_any;

            const bool sparse_anom =
                (d.run_lm_head != 0u) &&
                (ctrl->sparse_fallback_enabled != 0u) &&
                (ctrl->sparse_mode != 0u) &&
                (ctrl->rewind_this_step == 0u) &&
                (w.used_sparse_any != 0u || ctrl->force_rewind_once != 0u) &&
                ((ctrl->force_rewind_once != 0u) ||
                 (tail_risk > 10.0f) ||
                 (tail_risk > ctrl->sparse_risk_thresh && min_margin < ctrl->sparse_margin_thresh));

            const bool ffn_anom =
                (d.run_lm_head != 0u) &&
                (ctrl->ffn_skip_rewind_enabled != 0u) &&
                (ctrl->ffn_skip_mode != kSplitFfnSkipOff) &&
                (ctrl->ffn_skip_active != 0u) &&
                (ctrl->rewind_this_step == 0u) &&
                (ctrl->used_ffn_skip_this_step != 0u) &&
                (min_margin < ctrl->ffn_skip_margin_thresh);

            if (sparse_anom || ffn_anom) {
                ctrl->force_rewind_once = 0u;
                ctrl->rewind_this_step = 1u;
                ctrl->total_rewinds += 1u;
                if (sparse_anom) {
                    ctrl->sparse_mode = 0u;
                    ctrl->full_fallback_steps = 8u;
                    ctrl->sparse_fallbacks += 1u;
                }
                if (ffn_anom) {
                    ctrl->ffn_skip_active = 0u;
                    ctrl->ffn_skip_rewinds += 1u;
                }
                do_rewind = 1u;
            } else {
                if (ctrl->rewind_this_step == 0u && ctrl->full_fallback_steps > 0u) {
                    ctrl->full_fallback_steps -= 1u;
                    if (ctrl->full_fallback_steps == 0u) ctrl->sparse_mode = 1u;
                }
                ctrl->rewind_this_step = 0u;
                ctrl->ffn_skip_active = 1u;
                ctrl->steps_executed += 1u;
                do_rewind = 0u;
            }
        }
        __scoped_atomic_store_n(&w.rewind_flag, do_rewind, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        prof_mark(d, 0xFFFFFFFFu);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(512)
void shelf_muse_split_post_attn_res_pre_ff_norm_q2(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    prof_mark(d, 6u);
    MuseSplitWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    if (m < d.rows) {
        const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        constexpr std::uint32_t kGroups = kSplitHidden / 128u;

        __shared__ alignas(16) bf16_t s_norm[kSplitHidden];
        __shared__ float partial[16];

        for (std::uint32_t g = wave; g < kGroups; g += 16u) {
            const std::uint32_t col = g * 128u + lane * 4u;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (std::uint32_t sp = 0u; sp < kSplitOSplits; ++sp) {
                const float4 y = *reinterpret_cast<const float4*>(&w.accum_o[sp][m][col]);
                v0 += y.x;
                v1 += y.y;
                v2 += y.z;
                v3 += y.w;
            }
            fwht128(v0, v1, v2, v3, lane);
            const std::uint16_t* svh = l.svh[kMuseO];
            s_norm[col + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh[col + 0u]));
            s_norm[col + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh[col + 1u]));
            s_norm[col + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh[col + 2u]));
            s_norm[col + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh[col + 3u]));
        }
        __syncthreads();
        const float inv_post = inverse_rms_hidden_cta<512u>(s_norm, d.post_norm_eps, partial);
        if (m == 0u && t == 0u && d.ctrl != nullptr) d.ctrl->ffn_executed_layers += 1u;

        for (std::uint32_t i4 = t; i4 < kSplitHidden / 4u; i4 += 512u) {
            const std::uint32_t i = i4 * 4u;
            const uint2 hraw = *reinterpret_cast<const uint2*>(w.hidden[m] + i);
            const uint2 nraw = *reinterpret_cast<const uint2*>(s_norm + i);
            const uint2 wraw = *reinterpret_cast<const uint2*>(l.post_attention_layernorm + i);
            auto upd = [&](std::uint16_t hb, std::uint16_t nb, std::uint16_t wb) -> std::uint16_t {
                const float n = (bf16_bits_to_f32(nb) * inv_post) * (1.0f + bf16_bits_to_f32(wb));
                return to_bf16(bf16_bits_to_f32(hb) + bf16_to_f32(to_bf16(n))).data;
            };
            const uint2 out2 = make_uint2(
                static_cast<std::uint32_t>(upd(static_cast<std::uint16_t>(hraw.x & 0xFFFFu),
                                               static_cast<std::uint16_t>(nraw.x & 0xFFFFu),
                                               static_cast<std::uint16_t>(wraw.x & 0xFFFFu))) |
                    (static_cast<std::uint32_t>(upd(static_cast<std::uint16_t>(hraw.x >> 16u),
                                                    static_cast<std::uint16_t>(nraw.x >> 16u),
                                                    static_cast<std::uint16_t>(wraw.x >> 16u))) << 16u),
                static_cast<std::uint32_t>(upd(static_cast<std::uint16_t>(hraw.y & 0xFFFFu),
                                               static_cast<std::uint16_t>(nraw.y & 0xFFFFu),
                                               static_cast<std::uint16_t>(wraw.y & 0xFFFFu))) |
                    (static_cast<std::uint32_t>(upd(static_cast<std::uint16_t>(hraw.y >> 16u),
                                                    static_cast<std::uint16_t>(nraw.y >> 16u),
                                                    static_cast<std::uint16_t>(wraw.y >> 16u))) << 16u));
            *reinterpret_cast<uint2*>(w.hidden[m] + i) = out2;
            *reinterpret_cast<uint2*>(s_norm + i) = out2;
        }
        __syncthreads();
        const float inv_ff = inverse_rms_hidden_cta<512u>(s_norm, d.rms_norm_eps, partial);

        for (std::uint32_t g = wave; g < kGroups; g += 16u) {
            const std::uint32_t base = g * 128u + lane * 4u;
            const uint2 hraw = *reinterpret_cast<const uint2*>(s_norm + base);
            const uint2 wraw = *reinterpret_cast<const uint2*>(l.pre_feedforward_layernorm + base);
            const float x0 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.x & 0xFFFFu)) * inv_ff) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.x & 0xFFFFu)))));
            const float x1 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.x >> 16u)) * inv_ff) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.x >> 16u)))));
            const float x2 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.y & 0xFFFFu)) * inv_ff) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.y & 0xFFFFu)))));
            const float x3 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.y >> 16u)) * inv_ff) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.y >> 16u)))));
            quant_group_from_f32_warp(x0, x1, x2, x3, l.suh[kMuseMlpGate], &w.codes[0][g][0][0][0][0], &w.scales[0][g][m], g, m, lane);
            quant_group_from_f32_warp(x0, x1, x2, x3, l.suh[kMuseMlpUp], &w.codes[1][g][0][0][0][0], &w.scales[1][g][m], g, m, lane);
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(512)
void shelf_muse_split_post_ff_tap_next_pre_attn(const MuseSplitLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *na->dyn;
    prof_mark(d, 10u);
    MuseSplitWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    if (m < d.rows) {
        const std::uint32_t lidx = na->layer_idx;
        const MuseGlimmerLayerDesc& l = d.layers[lidx];
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        constexpr std::uint32_t kGroups = kSplitHidden / 128u;

        __shared__ alignas(16) bf16_t s_norm[kSplitHidden];
        __shared__ float partial[16];

        for (std::uint32_t g = wave; g < kGroups; g += 16u) {
            const std::uint32_t col = g * 128u + lane * 4u;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (std::uint32_t sp = 0u; sp < kSplitMlpDownSplits; ++sp) {
                const float4 y = *reinterpret_cast<const float4*>(&w.accum_mlp_down[sp][m][col]);
                v0 += y.x;
                v1 += y.y;
                v2 += y.z;
                v3 += y.w;
            }
            fwht128(v0, v1, v2, v3, lane);
            const std::uint16_t* svh = l.svh[kMuseMlpDown];
            s_norm[col + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh[col + 0u]));
            s_norm[col + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh[col + 1u]));
            s_norm[col + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh[col + 2u]));
            s_norm[col + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh[col + 3u]));
        }
        __syncthreads();
        const float inv_post = inverse_rms_hidden_cta<512u>(s_norm, d.post_norm_eps, partial);

        const std::uint32_t tp = na->tap_slot;
        bf16_t* tap_dst = (tp < d.tap_count && d.tap_outputs[tp] != nullptr)
                              ? (d.tap_outputs[tp] + static_cast<std::size_t>(m) * kSplitHidden)
                              : nullptr;
        const bool is_last = (lidx + 1u >= d.layer_count);
        bf16_t* out_dst = (is_last && d.output_hidden != nullptr)
                              ? (d.output_hidden + static_cast<std::size_t>(m) * kSplitHidden)
                              : nullptr;
        bf16_t* sel_dst = (is_last && d.run_lm_head != 0u && m < d.output_rows && d.selected_out != nullptr)
                              ? (d.selected_out + static_cast<std::size_t>(m) * kSplitHidden)
                              : nullptr;

        for (std::uint32_t i4 = t; i4 < kSplitHidden / 4u; i4 += 512u) {
            const std::uint32_t i = i4 * 4u;
            const uint2 hraw = *reinterpret_cast<const uint2*>(w.hidden[m] + i);
            const uint2 nraw = *reinterpret_cast<const uint2*>(s_norm + i);
            const uint2 wraw = *reinterpret_cast<const uint2*>(l.post_feedforward_layernorm + i);
            auto upd = [&](std::uint16_t hb, std::uint16_t nb, std::uint16_t wb) -> std::uint16_t {
                const float n = (bf16_bits_to_f32(nb) * inv_post) * (1.0f + bf16_bits_to_f32(wb));
                return to_bf16(bf16_bits_to_f32(hb) + bf16_to_f32(to_bf16(n))).data;
            };
            const uint2 out2 = make_uint2(
                static_cast<std::uint32_t>(upd(static_cast<std::uint16_t>(hraw.x & 0xFFFFu),
                                               static_cast<std::uint16_t>(nraw.x & 0xFFFFu),
                                               static_cast<std::uint16_t>(wraw.x & 0xFFFFu))) |
                    (static_cast<std::uint32_t>(upd(static_cast<std::uint16_t>(hraw.x >> 16u),
                                                    static_cast<std::uint16_t>(nraw.x >> 16u),
                                                    static_cast<std::uint16_t>(wraw.x >> 16u))) << 16u),
                static_cast<std::uint32_t>(upd(static_cast<std::uint16_t>(hraw.y & 0xFFFFu),
                                               static_cast<std::uint16_t>(nraw.y & 0xFFFFu),
                                               static_cast<std::uint16_t>(wraw.y & 0xFFFFu))) |
                    (static_cast<std::uint32_t>(upd(static_cast<std::uint16_t>(hraw.y >> 16u),
                                                    static_cast<std::uint16_t>(nraw.y >> 16u),
                                                    static_cast<std::uint16_t>(wraw.y >> 16u))) << 16u));
            *reinterpret_cast<uint2*>(w.hidden[m] + i) = out2;
            *reinterpret_cast<uint2*>(s_norm + i) = out2;
            if (tap_dst != nullptr) *reinterpret_cast<uint2*>(tap_dst + i) = out2;
            if (out_dst != nullptr) *reinterpret_cast<uint2*>(out_dst + i) = out2;
            if (sel_dst != nullptr) *reinterpret_cast<uint2*>(sel_dst + i) = out2;
        }
        __syncthreads();
        const float inv_next = inverse_rms_hidden_cta<512u>(s_norm, d.rms_norm_eps, partial);

        if (!is_last) {
            const MuseGlimmerLayerDesc& nl = d.layers[lidx + 1u];
            for (std::uint32_t g = wave; g < kGroups; g += 16u) {
                const std::uint32_t base = g * 128u + lane * 4u;
                const uint2 hraw = *reinterpret_cast<const uint2*>(s_norm + base);
                const uint2 wraw = *reinterpret_cast<const uint2*>(nl.input_layernorm + base);
                const float x0 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.x & 0xFFFFu)) * inv_next) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.x & 0xFFFFu)))));
                const float x1 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.x >> 16u)) * inv_next) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.x >> 16u)))));
                const float x2 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.y & 0xFFFFu)) * inv_next) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.y & 0xFFFFu)))));
                const float x3 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.y >> 16u)) * inv_next) * (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.y >> 16u)))));
                #pragma unroll
                for (std::uint32_t p = 0u; p < 4u; ++p) {
                    quant_group_from_f32_warp(x0, x1, x2, x3, nl.suh[p], &w.codes[p][g][0][0][0][0], &w.scales[p][g][m], g, m, lane);
                }
            }
        } else if (d.run_lm_head != 0u && m < d.output_rows) {
            for (std::uint32_t g = wave; g < kGroups; g += 16u) {
                const std::uint32_t base = g * 128u + lane * 4u;
                const uint2 hraw = *reinterpret_cast<const uint2*>(s_norm + base);
                const uint2 wraw = *reinterpret_cast<const uint2*>(d.final_norm_param + base);
                const float x0 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.x & 0xFFFFu)) * inv_next) * bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.x & 0xFFFFu))));
                const float x1 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.x >> 16u)) * inv_next) * bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.x >> 16u))));
                const float x2 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.y & 0xFFFFu)) * inv_next) * bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.y & 0xFFFFu))));
                const float x3 = bf16_to_f32(to_bf16((bf16_bits_to_f32(static_cast<std::uint16_t>(hraw.y >> 16u)) * inv_next) * bf16_bits_to_f32(static_cast<std::uint16_t>(wraw.y >> 16u))));
                quant_group_from_f32_warp(x0, x1, x2, x3, d.lm_suh, &w.codes[0][g][0][0][0][0], &w.scales[0][g][m], g, m, lane, &w.lm_gbias[g][m]);
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_tail_hs_fwd(const MuseSplitDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *dp;
    if (d.run_lm_head != 0u && d.use_head_screen != 0u && d.output_rows > 0u) {
        prof_mark(d, 11u);
        MuseSplitWorkspace& w = *d.workspace;
        const std::uint32_t blk = blockIdx.x;
        const std::uint32_t lm_groups = d.lm_head_rows >> 7u;
        if (blk < lm_groups) {
            const std::uint32_t tid = threadIdx.x;
            const std::uint32_t wave = tid >> 5u;
            const std::uint32_t lane = tid & 31u;
            const std::uint32_t col = lane & 15u;
            const std::uint32_t half = lane >> 4u;
            const std::uint32_t rows = d.output_rows;
            const std::uint32_t vocab = d.lm_head_rows;
            const std::uint32_t j = blk * 128u + wave * 16u + col;
            constexpr std::uint32_t kGroups = kSplitHidden / 128u;
            const std::uint32_t m_base = half * 8u;
            const bool a_ok = col < rows;

            float out[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            const auto* codes_u4 = static_cast<const uint4*>(d.hs_codes);
            const std::uint16_t* scales_hs = d.hs_scales;
            const uint4* col_base = codes_u4 + j;
            uint4 cw = col_base[static_cast<std::size_t>(half) * vocab];
            uint4 hi4 = make_uint4(0u, 0u, 0u, 0u);
            if (half == 0u) {
                hi4 = col_base[static_cast<std::size_t>(2u) * vocab];
            }

            auto u4_lane = [](const uint4& v, int q) -> std::uint32_t {
                return q == 0 ? v.x : (q == 1 ? v.y : (q == 2 ? v.z : v.w));
            };

            for (std::uint32_t g = 0u; g < kGroups; ++g) {
                const std::uint32_t hi_z = __shfl_xor(hi4.z, 16, 32);
                const std::uint32_t hi_w = __shfl_xor(hi4.w, 16, 32);
                const std::uint32_t hw0 = (half == 0u) ? hi4.x : hi_z;
                const std::uint32_t hw1 = (half == 0u) ? hi4.y : hi_w;

                uint4 nxt_cw = cw;
                uint4 nxt_hi4 = hi4;
                if (g + 1u < kGroups) {
                    const std::uint32_t gn = g + 1u;
                    nxt_cw = col_base[static_cast<std::size_t>(3u * gn + half) * vocab];
                    if (half == 0u) {
                        nxt_hi4 = col_base[static_cast<std::size_t>(3u * gn + 2u) * vocab];
                    }
                }
                const float sw = f16_bits_to_f32(scales_hs[static_cast<std::size_t>(g) * vocab + j]);
                const std::int8_t* arow = a_ok ? (&w.codes[0][g][0][half][col][0]) : nullptr;

                detail::int32x8_t acc{0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const std::uint32_t wq = u4_lane(cw, q);
                    const std::uint32_t hw = (q < 2) ? hw0 : hw1;
                    const std::uint32_t hs = (q & 1) ? ((hw >> 6u) & 0x03fc03fcu) : ((hw & 0x00ff00ffu) << 2u);

                    const std::uint32_t p0 = (wq & 0x00030003u) | (hs & 0x00040004u);
                    const std::uint32_t p1 = ((wq >> 2u) & 0x00030003u) | ((hs >> 1u) & 0x00040004u);
                    const std::uint32_t p2 = ((wq >> 4u) & 0x00030003u) | ((hs >> 2u) & 0x00040004u);
                    const std::uint32_t p3 = ((wq >> 6u) & 0x00030003u) | ((hs >> 3u) & 0x00040004u);
                    const std::uint32_t p4 = ((wq >> 8u) & 0x00030003u) | ((hs >> 4u) & 0x00040004u);
                    const std::uint32_t p5 = ((wq >> 10u) & 0x00030003u) | ((hs >> 5u) & 0x00040004u);
                    const std::uint32_t p6 = ((wq >> 12u) & 0x00030003u) | ((hs >> 6u) & 0x00040004u);
                    const std::uint32_t p7 = ((wq >> 14u) & 0x00030003u) | ((hs >> 7u) & 0x00040004u);

                    const std::uint32_t lo0 = __builtin_amdgcn_perm(p1, p0, 0x06040200u);
                    const std::uint32_t lo1 = __builtin_amdgcn_perm(p3, p2, 0x06040200u);
                    const std::uint32_t hi0 = __builtin_amdgcn_perm(p5, p4, 0x06040200u);
                    const std::uint32_t hi1 = __builtin_amdgcn_perm(p7, p6, 0x06040200u);

                    const std::uint32_t send0 = (half == 0u) ? hi0 : lo0;
                    const std::uint32_t send1 = (half == 0u) ? hi1 : lo1;
                    const std::uint32_t recv0 = __shfl_xor(send0, 16, 32);
                    const std::uint32_t recv1 = __shfl_xor(send1, 16, 32);

                    const detail::int32x2_t bA{
                        static_cast<std::int32_t>((half == 0u) ? lo0 : recv0),
                        static_cast<std::int32_t>((half == 0u) ? lo1 : recv1)};
                    const detail::int32x2_t bB{
                        static_cast<std::int32_t>((half == 0u) ? recv0 : hi0),
                        static_cast<std::int32_t>((half == 0u) ? recv1 : hi1)};

                    const detail::int32x2_t aA =
                        a_ok ? *reinterpret_cast<const detail::int32x2_t*>(arow + static_cast<std::uint32_t>(q) * 256u)
                             : detail::int32x2_t{0, 0};
                    const detail::int32x2_t aB =
                        a_ok ? *reinterpret_cast<const detail::int32x2_t*>(arow + static_cast<std::uint32_t>(q + 4) * 256u)
                             : detail::int32x2_t{0, 0};
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aA, true, bA, acc, false);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aB, true, bB, acc, false);
                }
                if (m_base < rows) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 8u; ++i) {
                        const std::uint32_t m = m_base + i;
                        if (m < rows) {
                            out[i] += (sw * w.scales[0][g][m]) * (static_cast<float>(acc[i]) - w.lm_gbias[g][m]);
                        }
                    }
                }
                cw = nxt_cw;
                hi4 = nxt_hi4;
            }

            __shared__ float wmax[kSplitMaxRows][8];
            const float cap = d.final_logit_softcapping;
            const float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
            if (m_base < rows) {
                #pragma unroll
                for (std::uint32_t i = 0u; i < 8u; ++i) {
                    const std::uint32_t m = m_base + i;
                    if (m < rows) {
                        const float raw_v = out[i];
                        if (d.write_logits != 0u && d.logits_out != nullptr) {
                            float lv = raw_v * d.output_multiplier;
                            if (cap > 0.0f) lv = cap * tanhf(lv * inv_cap);
                            d.logits_out[static_cast<std::size_t>(m) * vocab + j] = lv;
                        }
                        float mv = (j < d.vocab_size && raw_v == raw_v) ? raw_v : -FLT_MAX;
                        #pragma unroll
                        for (int o = 8; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_xor(mv, o, 32));
                        if (col == 0u) wmax[m][wave] = mv;
                    }
                }
            }
            __syncthreads();
            if (tid < rows) {
                const float m0 = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
                const float m1 = fmaxf(fmaxf(wmax[tid][4], wmax[tid][5]), fmaxf(wmax[tid][6], wmax[tid][7]));
                w.hs_bmax[tid][blk] = fmaxf(m0, m1);
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_tail_hs_pick(const MuseSplitDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *dp;
    if (d.run_lm_head != 0u && d.use_head_screen != 0u && d.output_rows > 0u) {
        MuseSplitWorkspace& w = *d.workspace;
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        const std::uint32_t nb = d.lm_head_rows >> 7u;
        const std::uint32_t rows = d.output_rows;
        const std::uint32_t hot = min(d.hs_hot, nb);

        __shared__ std::uint32_t s_seen[kSplitLmMaxGroups];
        __shared__ std::uint32_t s_cnt;
        for (std::uint32_t g = t; g < nb; g += 256u) s_seen[g] = 0u;
        if (t == 0u) s_cnt = 0u;
        __syncthreads();

        for (std::uint32_t m = wave; m < rows; m += 8u) {
            const float* bm = w.hs_bmax[m];
            float lo = FLT_MAX;
            float hi = -FLT_MAX;
            for (std::uint32_t g = lane; g < nb; g += 32u) {
                const float v = bm[g];
                lo = fminf(lo, v);
                hi = fmaxf(hi, v);
            }
            lo = -device::wave32_max(-lo);
            hi = device::wave32_max(hi);
            float lo_t = lo;
            float hi_t = hi;
            for (int it = 0; it < 16; ++it) {
                const float mid = 0.5f * (lo_t + hi_t);
                std::uint32_t cnt = 0u;
                for (std::uint32_t g = lane; g < nb; g += 32u) {
                    if (bm[g] >= mid) ++cnt;
                }
                const std::uint32_t tot = static_cast<std::uint32_t>(device::wave32_sum(static_cast<float>(cnt)));
                if (tot > hot) lo_t = mid;
                else hi_t = mid;
            }
            std::uint32_t picked = 0u;
            for (std::uint32_t g = lane; g < nb; g += 32u) {
                if (bm[g] >= hi_t) {
                    atomicOr(&s_seen[g], 1u << m);
                    ++picked;
                }
            }
            const std::uint32_t tot_hi = static_cast<std::uint32_t>(device::wave32_sum(static_cast<float>(picked)));
            if (tot_hi < hot) {
                std::uint32_t need = hot - tot_hi;
                for (std::uint32_t g = lane; g < nb; g += 32u) {
                    const float v = bm[g];
                    const bool tie = (v < hi_t && v >= lo_t);
                    const std::uint32_t mask = __ballot(tie);
                    if (mask != 0u) {
                        const std::uint32_t rank = __popc(mask & ((1u << lane) - 1u));
                        if (tie && rank < need) {
                            atomicOr(&s_seen[g], 1u << m);
                        }
                        const std::uint32_t added = __popc(mask);
                        if (added >= need) {
                            need = 0u;
                        } else {
                            need -= added;
                        }
                    }
                    if (need == 0u) break;
                }
            }
        }
        __syncthreads();

        const std::uint32_t cap_u = min(d.hs_max_unique, kSplitHsMaxUnique);
        for (std::uint32_t g = t; g < nb; g += 256u) {
            const std::uint32_t mk = s_seen[g];
            if (mk != 0u) {
                const std::uint32_t idx = atomicAdd(&s_cnt, 1u);
                if (idx < cap_u) {
                    w.hs_unique_blocks[idx] = g;
                    w.hs_row_masks[idx] = mk;
                }
            }
        }
        __syncthreads();
        if (t == 0u) {
            w.hs_unique_count = min(s_cnt, cap_u);
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_tail_hs_refine6(const MuseSplitDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *dp;
    if (d.run_lm_head != 0u && d.use_head_screen != 0u && d.output_rows > 0u) {
        prof_mark(d, 12u);
        MuseSplitWorkspace& w = *d.workspace;
        const std::uint32_t u = blockIdx.x;
        const std::uint32_t ucnt = min(w.hs_unique_count, d.hs_max_unique);
        if (u < ucnt) {
            const std::uint32_t g = w.hs_unique_blocks[u];
            const std::uint32_t wave = threadIdx.x >> 5u;
            const std::uint32_t lane = threadIdx.x & 31u;
            const std::uint32_t nt = g * 8u + wave;
            const std::uint32_t rows = d.output_rows;
            constexpr std::uint32_t kGroups = kSplitHidden / 128u;

            __shared__ float s_y[kSplitMaxRows][128u];
            const auto* trellis = reinterpret_cast<const std::uint32_t*>(d.lm_trellis);
            const std::int8_t* codes = &w.codes[0][0][0][0][0][0];
            const float* scales = &w.scales[0][0][0];

            detail::exl3_wmma_wave_m16_packed<6u>(
                trellis, codes, scales, &s_y[0][0], 128u, wave * 16u, rows, kSplitHidden, nt, 0u, kGroups, lane);
            __syncthreads();

            for (std::uint32_t m = wave; m < rows; m += 8u) {
                const std::uint32_t col_base = g * 128u + lane * 4u;
                const float4 y4 = *reinterpret_cast<const float4*>(&s_y[m][lane * 4u]);
                float v0 = y4.x, v1 = y4.y, v2 = y4.z, v3 = y4.w;
                fwht128(v0, v1, v2, v3, lane);
                const float sc_mul = kInvSqrt128 * d.output_multiplier;
                const float cap = d.final_logit_softcapping;
                const float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
                auto fin = [&](float v, std::uint32_t c) -> float {
                    float x = (v * sc_mul) * f16_bits_to_f32(d.lm_svh[c]);
                    if (cap > 0.0f) x = cap * tanhf(x * inv_cap);
                    return x;
                };
                const float l0 = fin(v0, col_base + 0u);
                const float l1 = fin(v1, col_base + 1u);
                const float l2 = fin(v2, col_base + 2u);
                const float l3 = fin(v3, col_base + 3u);
                if ((d.write_logits != 0u || d.write_refined_logits != 0u) && d.logits_out != nullptr) {
                    *reinterpret_cast<float4*>(
                        d.logits_out + static_cast<std::size_t>(m) * d.lm_head_rows + col_base) =
                        make_float4(l0, l1, l2, l3);
                }
                float b1 = -FLT_MAX;
                std::int32_t bi1 = 0;
                float b2 = -FLT_MAX;
                auto offer = [&](float val, std::uint32_t idx) {
                    if (idx >= d.vocab_size) return;
                    if (val > b1) {
                        b2 = b1;
                        b1 = val;
                        bi1 = static_cast<std::int32_t>(idx);
                    } else if (val > b2) {
                        b2 = val;
                    }
                };
                offer(l0, col_base + 0u);
                offer(l1, col_base + 1u);
                offer(l2, col_base + 2u);
                offer(l3, col_base + 3u);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float o1 = __shfl_xor(b1, off);
                    const std::int32_t oi1 = __shfl_xor(bi1, off);
                    const float o2 = __shfl_xor(b2, off);
                    if (o1 > b1 || (o1 == b1 && oi1 < bi1)) {
                        b2 = fmaxf(b1, o2);
                        b1 = o1;
                        bi1 = oi1;
                    } else if (o1 > b2) {
                        b2 = o1;
                    }
                }
                if (lane == 0u) {
                    w.lm_top1_val[m][u] = b1;
                    w.lm_top1_id[m][u] = bi1;
                    w.lm_top2_val[m][u] = b2;
                }
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_tail_sample_stoch_hs(const MuseSplitDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *dp;
    const std::uint32_t m = blockIdx.x;
    if (d.run_lm_head != 0u && d.stochastic_enabled != 0u && d.use_head_screen != 0u &&
        m < d.output_rows && d.output_sampling_params != nullptr &&
        d.logits_out != nullptr && d.sampled_out != nullptr) {
        const MuseSplitWorkspace& w = *d.workspace;
        const auto sp = d.output_sampling_params[m];
        const float* row_logits = d.logits_out + static_cast<std::size_t>(m) * d.lm_head_rows;
        const std::uint32_t ucnt = min(w.hs_unique_count, d.hs_max_unique);
        const std::int32_t tok =
            ::shelf::runtime::gpu_mcu::sampling::in_wgp_sample_screened_topk_gumbel_wgp(
                row_logits,
                d.vocab_size,
                reinterpret_cast<const std::int32_t*>(w.hs_unique_blocks),
                ucnt,
                sp.temperature,
                sp.top_p,
                sp.min_p,
                sp.top_k,
                sp.seed,
                sp.sample_index,
                0.0f,
                nullptr,
                0u,
                nullptr,
                0u,
                nullptr);
        if (threadIdx.x == 0u) {
            d.sampled_out[m] = tok;
            if (tok < 0) {
                ::shelf::kernel::sampling_report_error(d.error_word);
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_split_tail_sample_stoch_full(const MuseSplitDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseSplitDynamicArgs& d = *dp;
    const std::uint32_t m = blockIdx.x;
    if (d.run_lm_head != 0u && d.stochastic_enabled != 0u && d.use_head_screen == 0u &&
        m < d.output_rows && d.output_sampling_params != nullptr &&
        d.logits_out != nullptr && d.sampled_out != nullptr) {
        const auto sp = d.output_sampling_params[m];
        const float* row_logits = d.logits_out + static_cast<std::size_t>(m) * d.lm_head_rows;
        ::shelf::kernel::sampling_sample_row(
            row_logits,
            d.vocab_size,
            ::shelf::kernel::sampling_row_params(sp),
            d.sampled_out + m,
            d.error_word);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

}
}

#endif
