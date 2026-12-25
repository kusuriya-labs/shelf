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
#include <shelf/models/muse_glimmer/kernels/mcu_abi.h>
#include <shelf/models/muse_glimmer/kernels/sparse_fp8_cuboid.h>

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

using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void mcu_wave_lds_fence() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

__device__ __forceinline__ _Float16 mcu_bits_to_f16(std::uint16_t bits) {
    return __builtin_bit_cast(_Float16, bits);
}

__device__ __forceinline__ std::uint16_t mcu_shfl_lut(int lut_reg, std::uint32_t idx) {
    return static_cast<std::uint16_t>(__shfl(lut_reg, static_cast<int>(idx), 32));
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

__device__ __forceinline__ std::uint32_t muse_p2p_ld32_sys(const std::uint32_t* p) noexcept {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    std::uint32_t v;
    asm volatile("global_load_b32 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0"
                 : "=v"(v) : "v"(p) : "memory");
    return v;
#else
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ void muse_p2p_st32_sys(std::uint32_t* p, std::uint32_t v) noexcept {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("global_store_b32 %0, %1, off scope:SCOPE_SYS"
                 :: "v"(p), "v"(v) : "memory");
#else
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ void muse_p2p_st128_sys(uint4* p, uint4 v) noexcept {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    typedef std::uint32_t u32x4 __attribute__((ext_vector_type(4)));
    u32x4 vv = {v.x, v.y, v.z, v.w};
    asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" :: "v"(p), "v"(vv) : "memory");
#else
    auto* q = reinterpret_cast<std::uint64_t*>(p);
    __hip_atomic_store(q, static_cast<std::uint64_t>(v.x) | (static_cast<std::uint64_t>(v.y) << 32u),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(q + 1, static_cast<std::uint64_t>(v.z) | (static_cast<std::uint64_t>(v.w) << 32u),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ uint4 muse_p2p_ld128_sys(const uint4* p) noexcept {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    typedef std::uint32_t u32x4 __attribute__((ext_vector_type(4)));
    u32x4 vv;
    asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0"
                 : "=v"(vv) : "v"(p) : "memory");
    return make_uint4(vv[0], vv[1], vv[2], vv[3]);
#else
    const auto* q = reinterpret_cast<const std::uint64_t*>(p);
    const std::uint64_t lo = __hip_atomic_load(q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const std::uint64_t hi = __hip_atomic_load(q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return make_uint4(
        static_cast<std::uint32_t>(lo),
        static_cast<std::uint32_t>(lo >> 32u),
        static_cast<std::uint32_t>(hi),
        static_cast<std::uint32_t>(hi >> 32u));
#endif
}

__device__ __forceinline__ void muse_p2p_wait_stores() noexcept {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0" ::: "memory");
#else
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ void muse_p2p_ll_send(
    uint4* peer_w, std::uint32_t* peer_m, std::uint32_t k, uint4 v) noexcept {
    const std::uint32_t e0 = ::shelf::runtime::p2p_ll_encode_word(v.x);
    const std::uint32_t e1 = ::shelf::runtime::p2p_ll_encode_word(v.y);
    const std::uint32_t e2 = ::shelf::runtime::p2p_ll_encode_word(v.z);
    const std::uint32_t e3 = ::shelf::runtime::p2p_ll_encode_word(v.w);
    const std::uint32_t z = ::shelf::runtime::p2p_zero_lane_mask(e0, e1, e2, e3);
    if (z == 0u) {
        muse_p2p_st128_sys(peer_w + k, make_uint4(e0, e1, e2, e3));
    } else {
        auto* dst = reinterpret_cast<std::uint32_t*>(peer_w + k);
        if (e0) muse_p2p_st32_sys(dst, e0);
        if (e1) muse_p2p_st32_sys(dst + 1, e1);
        if (e2) muse_p2p_st32_sys(dst + 2, e2);
        if (e3) muse_p2p_st32_sys(dst + 3, e3);
        muse_p2p_st32_sys(peer_m + k, ::shelf::runtime::p2p_ll_mask_word(z));
    }
}

__device__ __forceinline__ uint4 muse_p2p_ll_recv(
    std::uint32_t* fg_aborted, std::uint32_t* error_word,
    uint4* my_w, std::uint32_t* my_m, std::uint32_t k) noexcept {
    uint4 w = make_uint4(0u, 0u, 0u, 0u);
    constexpr std::uint32_t kWatchdogTicks = 500000000u;
    std::uint32_t start_ts = 0u;
    bool used_mask = false;
    for (std::uint32_t spins = 1u;; ++spins) {
        w = muse_p2p_ld128_sys(my_w + k);
        const std::uint32_t zl = ::shelf::runtime::p2p_zero_lane_mask(w.x, w.y, w.z, w.w);
        if (zl == 0u) break;
        const std::uint32_t m = muse_p2p_ld32_sys(my_m + k);
        if (::shelf::runtime::p2p_ll_is_complete(w.x, w.y, w.z, w.w, m, used_mask)) {
            break;
        }
        if ((spins & 255u) == 0u) {
            bool timed_out = false;
            const std::uint32_t now_ts = static_cast<std::uint32_t>(wall_clock64());
            if (spins == 256u) {
                start_ts = now_ts;
            } else if (static_cast<std::uint32_t>(now_ts - start_ts) >= kWatchdogTicks) {
                timed_out = true;
            }
            if (timed_out || (fg_aborted != nullptr && muse_p2p_ld32_sys(fg_aborted) != 0u)) {
                if (timed_out && fg_aborted != nullptr) {
                    muse_p2p_st32_sys(fg_aborted, 1u);
                }
                if (error_word != nullptr) {
                    muse_p2p_st32_sys(error_word, 2u);
                }
                return make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    muse_p2p_st128_sys(my_w + k, make_uint4(0u, 0u, 0u, 0u));
    if (used_mask) {
        muse_p2p_st32_sys(my_m + k, 0u);
    }
    return make_uint4(::shelf::runtime::p2p_ll_decode_word(w.x),
                      ::shelf::runtime::p2p_ll_decode_word(w.y),
                      ::shelf::runtime::p2p_ll_decode_word(w.z),
                      ::shelf::runtime::p2p_ll_decode_word(w.w));
}

__device__ __forceinline__ std::uint32_t muse_bf16x2_add(std::uint32_t a, std::uint32_t b) noexcept {
    const float lo = bf16_bits_to_f32(static_cast<std::uint16_t>(a & 0xFFFFu)) +
                     bf16_bits_to_f32(static_cast<std::uint16_t>(b & 0xFFFFu));
    const float hi = bf16_bits_to_f32(static_cast<std::uint16_t>(a >> 16u)) +
                     bf16_bits_to_f32(static_cast<std::uint16_t>(b >> 16u));
    return static_cast<std::uint32_t>(to_bf16(lo).data) |
           (static_cast<std::uint32_t>(to_bf16(hi).data) << 16u);
}

__device__ __forceinline__ void muse_tp2_allreduce_s_norm_cta(
    const MuseMcuDynamicArgs& d,
    bf16_t* s_norm,
    std::uint32_t m,
    std::uint32_t barrier_idx) noexcept {
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t slot = barrier_idx & 1u;
    const std::size_t slot_off =
        (static_cast<std::size_t>(slot) * kMuseMcuMaxRows + m) * kMuseMcuTpSlotStrideBytes;
    auto* peer_base = static_cast<std::uint8_t*>(d.tp_peer_inbox) + slot_off;
    auto* my_base = static_cast<std::uint8_t*>(d.tp_my_inbox) + slot_off;
    auto* peer_w = reinterpret_cast<uint4*>(peer_base);
    auto* peer_m = reinterpret_cast<std::uint32_t*>(peer_base + kMuseMcuTpRowPayloadBytes);
    auto* my_w = reinterpret_cast<uint4*>(my_base);
    auto* my_m = reinterpret_cast<std::uint32_t*>(my_base + kMuseMcuTpRowPayloadBytes);

    constexpr std::uint32_t kVecs = kMuseMcuTpRowPayloadBytes >> 4u;
    auto* s_norm4 = reinterpret_cast<uint4*>(s_norm);
    for (std::uint32_t i = t; i < kVecs; i += 512u) {
        muse_p2p_ll_send(peer_w, peer_m, i, s_norm4[i]);
    }
    for (std::uint32_t i = t; i < kVecs; i += 512u) {
        const uint4 a = s_norm4[i];
        const uint4 b = muse_p2p_ll_recv(d.tp_aborted, d.error_word, my_w, my_m, i);
        s_norm4[i] = make_uint4(
            muse_bf16x2_add(a.x, b.x),
            muse_bf16x2_add(a.y, b.y),
            muse_bf16x2_add(a.z, b.z),
            muse_bf16x2_add(a.w, b.w));
    }
    muse_p2p_wait_stores();
    __syncthreads();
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
        dst_group_codes + (s * 2u + h) * (kMuseMcuMaxRows * 8u) + m * 8u + in_h) = packed;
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
    for (std::uint32_t i = t; i < kMuseMcuHidden / 8u; i += kThreads) {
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
        partial[0] = rsqrtf(s / static_cast<float>(kMuseMcuHidden) + eps);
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
    std::uint32_t pos, std::uint32_t kvh, std::uint32_t kv_heads,
    const bf16_t* k_vec, const bf16_t* v_vec) {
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
        const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(kv_heads) * kMuseMcuHeadDim;
        const std::uint64_t sink_elems_slot =
            static_cast<std::uint64_t>(kv.sink_slot_tokens) * sink_elems_tok;
        const std::uint64_t sink_elems_layer =
            static_cast<std::uint64_t>(kv.sink_slots) * sink_elems_slot;
        const std::uint64_t soff =
            static_cast<std::uint64_t>(vlayer) * sink_elems_layer +
            static_cast<std::uint64_t>(sid) * sink_elems_slot +
            static_cast<std::uint64_t>(page_off) * sink_elems_tok +
            static_cast<std::uint64_t>(kvh) * kMuseMcuHeadDim + d0;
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
        static_cast<std::uint64_t>(stride_pages) * kPageTokens * kv_heads;
    const std::uint64_t vec =
        static_cast<std::uint64_t>(vlayer) * vecs_per_layer +
        (static_cast<std::uint64_t>(local_page) * kPageTokens + page_off) * kv_heads + kvh;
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
        static_cast<std::uint64_t>(kvh) * kMuseMcuHeadDim + d0;
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        kv.k_pool[off + e] = k_vec[d0 + e];
        kv.v_pool[off + e] = v_vec[d0 + e];
    }
}

template <bool kIsRotG4, std::uint32_t kKBits>
__device__ __forceinline__ void update_cuboid_inline_warp(
    const MuseMcuDynamicArgs& a,
    std::uint32_t global_layer_idx,
    std::uint32_t kv_layer_index,
    std::uint32_t phys,
    std::uint32_t page_base,
    std::uint32_t page_off,
    std::uint32_t row_begin,
    std::uint32_t row_end,
    std::uint32_t kvh,
    const MuseMcuWorkspace& w) {
    if (a.sparse_k_min_fp8 == nullptr || a.sparse_k_max_fp8 == nullptr ||
        global_layer_idx >= a.sparse_num_global_layers || phys >= a.sparse_kv_num_pages) {
        return;
    }
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t d0 = lane * 4u;
    const std::uint32_t kv_heads = a.local_kv_heads;
    const std::size_t head_idx =
        (static_cast<std::size_t>(global_layer_idx) * a.sparse_kv_num_pages + phys) * kv_heads + kvh;
    const std::size_t dst_off = head_idx * kMuseMcuHeadDim + d0;

    float kmin[4] = {FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX};
    float kmax[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};

    if (page_off > 0u) {
        for (std::uint32_t tok = 0u; tok < page_off; ++tok) {
            float kv[4];
            if constexpr (kIsRotG4) {
                using namespace shelf::kernel::detail::rotg4;
                const auto& rkv = a.kv_rotg4;
                const std::uint32_t pos = page_base + tok;
                const std::uint32_t vphys = vector_live(phys);
                const std::uint32_t vlayer_l = vector_live(kv_layer_index);
                const std::uint32_t sid =
                    (rkv.format.sink_tokens > 0u && pos < rkv.format.sink_tokens &&
                     rkv.page_sink_ids != nullptr && rkv.sink_slots > 0u &&
                     tok < rkv.sink_slot_tokens)
                        ? rkv.page_sink_ids[vphys]
                        : 0xFFFFFFFFu;
                if (sid < rkv.sink_slots && rkv.k_sink_pool != nullptr) {
                    const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(kv_heads) * kMuseMcuHeadDim;
                    const std::uint64_t sink_elems_slot =
                        static_cast<std::uint64_t>(rkv.sink_slot_tokens) * sink_elems_tok;
                    const std::uint64_t sink_elems_layer =
                        static_cast<std::uint64_t>(rkv.sink_slots) * sink_elems_slot;
                    const std::uint64_t soff =
                        static_cast<std::uint64_t>(vlayer_l) * sink_elems_layer +
                        static_cast<std::uint64_t>(sid) * sink_elems_slot +
                        static_cast<std::uint64_t>(tok) * sink_elems_tok +
                        static_cast<std::uint64_t>(kvh) * kMuseMcuHeadDim + d0;
                    #pragma unroll
                    for (std::uint32_t e = 0u; e < 4u; ++e) {
                        kv[e] = __half2float(__ushort_as_half(rkv.k_sink_pool[soff + e]));
                    }
                } else {
                    const std::uint32_t vram_pages = rkv.vram_num_pages != 0u ? rkv.vram_num_pages : rkv.num_pages;
                    const bool is_host = (rkv.k_host_pool != nullptr && vphys >= vram_pages);
                    const std::uint32_t local_page = is_host ? (vphys - vram_pages) : vphys;
                    const std::uint32_t stride_pages = is_host ? rkv.host_num_pages : vram_pages;
                    const std::uint64_t vecs_per_layer =
                        static_cast<std::uint64_t>(stride_pages) * kPageTokens * kv_heads;
                    const std::uint64_t vec =
                        static_cast<std::uint64_t>(vlayer_l) * vecs_per_layer +
                        (static_cast<std::uint64_t>(local_page) * kPageTokens + tok) * kv_heads + kvh;
                    constexpr std::uint32_t kKSlotBytes = (kKBits == 5u) ? 88u : 72u;
                    decode_rotg4_128_rot4(
                        (is_host ? rkv.k_host_pool : rkv.k_pool) + vec * kKSlotBytes,
                        kKBits, lane, kv);
                }
                wht128_warp(kv, lane);
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    kv[e] *= sign_of(d0 + e, kSaltKQ);
                }
            } else {
                const auto& bkv = a.kv_bf16;
                const std::uint64_t off =
                    static_cast<std::uint64_t>(kv_layer_index) * bkv.elems_per_layer +
                    static_cast<std::uint64_t>(phys) * bkv.elems_per_page +
                    static_cast<std::uint64_t>(tok) * bkv.elems_per_token +
                    static_cast<std::uint64_t>(kvh) * kMuseMcuHeadDim + d0;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    kv[e] = load_bf16(bkv.k_pool, off + e);
                }
            }
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                kmin[e] = fminf(kmin[e], kv[e]);
                kmax[e] = fmaxf(kmax[e], kv[e]);
            }
        }
    }

    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        const bf16_t* k_vec = w.k_ready[r] + kvh * kMuseMcuHeadDim;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            const float v = load_bf16(k_vec, d0 + e);
            kmin[e] = fminf(kmin[e], v);
            kmax[e] = fmaxf(kmax[e], v);
        }
    }

    *reinterpret_cast<std::uint32_t*>(a.sparse_k_min_fp8 + dst_off) =
        detail::quant_f32x4_to_fp8_e4m3_floor(kmin[0], kmin[1], kmin[2], kmin[3]);
    *reinterpret_cast<std::uint32_t*>(a.sparse_k_max_fp8 + dst_off) =
        detail::quant_f32x4_to_fp8_e4m3_ceil(kmax[0], kmax[1], kmax[2], kmax[3]);
}

__device__ __forceinline__ void load_bf16_page_to_lds(
    const state::PagedKVPoolBF16View& bkv,
    std::uint32_t vlayer,
    std::uint32_t phys,
    std::uint32_t page_base,
    std::uint32_t min_pos_any,
    std::uint32_t max_vis_tokens,
    std::uint32_t kvh,
    float (&k_lds)[kPageTokens][kMuseMcuHeadDim],
    float (&v_lds)[kPageTokens][kMuseMcuHeadDim]) {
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
            const std::uint64_t off =
                static_cast<std::uint64_t>(vlayer) * bkv.elems_per_layer +
                static_cast<std::uint64_t>(phys) * bkv.elems_per_page +
                static_cast<std::uint64_t>(tok) * bkv.elems_per_token +
                static_cast<std::uint64_t>(kvh) * kMuseMcuHeadDim + d0;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                kv_k[e] = load_bf16(bkv.k_pool, off + e);
                kv_v[e] = load_bf16(bkv.v_pool, off + e);
            }
        }
        *reinterpret_cast<float4*>(&k_lds[tok][d0]) = make_float4(kv_k[0], kv_k[1], kv_k[2], kv_k[3]);
        *reinterpret_cast<float4*>(&v_lds[tok][d0]) = make_float4(kv_v[0], kv_v[1], kv_v[2], kv_v[3]);
    }
    __syncthreads();
}

template <bool kIsRotG4>
__device__ __forceinline__ void load_q_row(
    const MuseMcuWorkspace& w,
    std::uint32_t m,
    std::uint32_t qh,
    std::uint32_t d0,
    float (&qv)[4]) {
    if constexpr (kIsRotG4) {
        const float4 q4 = *reinterpret_cast<const float4*>(&w.q_rot[m][qh * kMuseMcuHeadDim + d0]);
        qv[0] = q4.x;
        qv[1] = q4.y;
        qv[2] = q4.z;
        qv[3] = q4.w;
    } else {
        const bf16_t* qp = w.q_ready[m] + qh * kMuseMcuHeadDim + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) qv[e] = load_bf16(qp, e);
    }
}

template <bool kIsRotG4, std::uint32_t kKBits>
__device__ void qkv_rot_append_impl(const MuseMcuLayerNodeArgs* na) {
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const std::uint32_t rows = d.rows;
    const std::uint32_t b = blockIdx.x;
    if (b >= rows) return;
    const std::uint32_t lidx = na->layer_idx;
    const MuseGlimmerLayerDesc& l = d.layers[lidx];
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;
    const double* rope_inv = d.rope_inv_freq + static_cast<std::size_t>(l.rope_table_index) * d.rope_table_stride;

    __shared__ bf16_t s_head[8][kMuseMcuHeadDim];

    const std::uint32_t q_heads = d.local_q_heads;
    const std::uint32_t kv_heads = d.local_kv_heads;
    const std::uint32_t pos_b = static_cast<std::uint32_t>(d.positions[b]);
    const bool use_rope_pos = (d.rope_positions != nullptr) &&
        (d.has_tree_mask_dev == nullptr || *d.has_tree_mask_dev != 0u);
    const std::uint32_t rope_pos_b =
        use_rope_pos ? static_cast<std::uint32_t>(d.rope_positions[b]) : pos_b;
    for (std::uint32_t qh = wave; qh < q_heads; qh += 8u) {
        const std::uint32_t col = qh * kMuseMcuHeadDim + lane * 4u;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        #pragma unroll
        for (std::uint32_t sp = 0u; sp < kMuseMcuQkvSplits; ++sp) {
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
        bf16_t* qdst = w.q_ready[b] + qh * kMuseMcuHeadDim;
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
            *reinterpret_cast<float4*>(&w.q_rot[b][qh * kMuseMcuHeadDim + d0]) =
                make_float4(qr[0], qr[1], qr[2], qr[3]);
        }
    }

    if (b < rows && (na->flags & kMuseMcuNodeFlagReadOnlyKv) == 0u) {
        const std::uint32_t slot = static_cast<std::uint32_t>(d.slots[b]);
        const bool is_swa = (l.swa_layer_index != UINT32_MAX) && (d.swa_ring_pages > 0u);
        const std::uint32_t* table =
            d.table.block_tables + static_cast<std::size_t>(slot) * d.table.block_table_stride;
        const auto& rkv = is_swa ? d.swa_kv_rotg4 : d.kv_rotg4;
        const auto& bkv = is_swa ? d.swa_kv_bf16 : d.kv_bf16;
        const std::uint32_t max_pages = kIsRotG4 ? rkv.num_pages : bkv.num_pages;
        const std::uint32_t c_drop =
            (!is_swa && slot == d.crystal_slot) ? d.crystal_global_drop : 0u;
        const std::uint32_t kv_pos_b = is_swa ? pos_b : (pos_b + d.global_pos_offset - c_drop);
        const std::uint32_t lp = kv_pos_b / kPageTokens;
        const std::uint32_t phys = is_swa
            ? (slot * d.swa_ring_pages + (lp % d.swa_ring_pages))
            : ((lp < d.table.block_table_stride) ? table[lp] : UINT32_MAX);
        if (wave < kv_heads) {
            const std::uint32_t kvh = wave;
            const std::uint32_t kcol = kMuseMcuQuery + kvh * kMuseMcuHeadDim + lane * 4u;
            float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
            #pragma unroll
            for (std::uint32_t sp = 0u; sp < kMuseMcuQkvSplits; ++sp) {
                const float4 y = *reinterpret_cast<const float4*>(&w.accum_qkv[sp][b][kcol]);
                kv0 += y.x;
                kv1 += y.y;
                kv2 += y.z;
                kv3 += y.w;
            }
            fwht128(kv0, kv1, kv2, kv3, lane);
            const std::uint16_t* ksvh = l.svh[kMuseK] + kvh * kMuseMcuHeadDim;
            s_head[wave][lane * 4u + 0u] = to_bf16((kv0 * kInvSqrt128) * f16_bits_to_f32(ksvh[lane * 4u + 0u]));
            s_head[wave][lane * 4u + 1u] = to_bf16((kv1 * kInvSqrt128) * f16_bits_to_f32(ksvh[lane * 4u + 1u]));
            s_head[wave][lane * 4u + 2u] = to_bf16((kv2 * kInvSqrt128) * f16_bits_to_f32(ksvh[lane * 4u + 2u]));
            s_head[wave][lane * 4u + 3u] = to_bf16((kv3 * kInvSqrt128) * f16_bits_to_f32(ksvh[lane * 4u + 3u]));
            __syncwarp();
            weightless_norm_rope_head_warp(
                s_head[wave], w.k_ready[b] + kvh * kMuseMcuHeadDim,
                d.rms_norm_eps, l.apply_rope != 0u, rope_inv, rope_pos_b);
        } else if (wave >= 2u && wave < 2u + kv_heads) {
            const std::uint32_t kvh = wave - 2u;
            const std::uint32_t vcol = kMuseMcuQuery + kMuseMcuKv + kvh * kMuseMcuHeadDim + lane * 4u;
            float vv0 = 0.0f, vv1 = 0.0f, vv2 = 0.0f, vv3 = 0.0f;
            #pragma unroll
            for (std::uint32_t sp = 0u; sp < kMuseMcuQkvSplits; ++sp) {
                const float4 y = *reinterpret_cast<const float4*>(&w.accum_qkv[sp][b][vcol]);
                vv0 += y.x;
                vv1 += y.y;
                vv2 += y.z;
                vv3 += y.w;
            }
            fwht128(vv0, vv1, vv2, vv3, lane);
            const std::uint16_t* vsvh = l.svh[kMuseV] + kvh * kMuseMcuHeadDim;
            bf16_t* vdst = w.v_buf[b] + kvh * kMuseMcuHeadDim + lane * 4u;
            vdst[0] = to_bf16((vv0 * kInvSqrt128) * f16_bits_to_f32(vsvh[lane * 4u + 0u]));
            vdst[1] = to_bf16((vv1 * kInvSqrt128) * f16_bits_to_f32(vsvh[lane * 4u + 1u]));
            vdst[2] = to_bf16((vv2 * kInvSqrt128) * f16_bits_to_f32(vsvh[lane * 4u + 2u]));
            vdst[3] = to_bf16((vv3 * kInvSqrt128) * f16_bits_to_f32(vsvh[lane * 4u + 3u]));
        }
        __syncthreads();
        if (wave < kv_heads) {
            const std::uint32_t kvh = wave;
            if (phys < max_pages) {
                const bf16_t* kv_k = w.k_ready[b] + kvh * kMuseMcuHeadDim;
                const bf16_t* kv_v = w.v_buf[b] + kvh * kMuseMcuHeadDim;
                if constexpr (kIsRotG4) {
                    kv_append_rotg4_warp<kKBits>(rkv, l.kv_layer_index, phys, kv_pos_b, kvh, kv_heads, kv_k, kv_v);
                } else {
                    kv_append_bf16_warp(bkv, l.kv_layer_index, phys, kv_pos_b, kvh, kv_k, kv_v);
                }
            } else if (lane == 0u && d.error_word != nullptr) {
                atomicOr(d.error_word, 1u);
            }
        }
        if (l.global_layer_index != UINT32_MAX && d.sparse_k_min_fp8 != nullptr && d.sparse_k_max_fp8 != nullptr) {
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
                if (wave < kv_heads) {
                    const std::uint32_t kvh = wave;
                    std::uint32_t m = 0u;
                    while (m < rows) {
                        const std::uint32_t sm = static_cast<std::uint32_t>(d.slots[m]);
                        const std::uint32_t pm = d.positions[m] + d.global_pos_offset;
                        const std::uint32_t lpm = pm / kPageTokens;
                        std::uint32_t end_m = m + 1u;
                        while (end_m < rows &&
                               static_cast<std::uint32_t>(d.slots[end_m]) == sm &&
                               ((d.positions[end_m] + d.global_pos_offset) / kPageTokens) == lpm) {
                            ++end_m;
                        }
                        const std::uint32_t* tbl_m =
                            d.table.block_tables + static_cast<std::size_t>(sm) * d.table.block_table_stride;
                        const std::uint32_t phm =
                            (lpm < d.table.block_table_stride) ? tbl_m[lpm] : UINT32_MAX;
                        if (phm < max_pages) {
                            update_cuboid_inline_warp<kIsRotG4, kKBits>(
                                d, l.global_layer_index, l.kv_layer_index, phm,
                                lpm * kPageTokens, pm % kPageTokens, m, end_m, kvh, w);
                        }
                        m = end_m;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ bool muse_kv_pos_masked(
    const MuseMcuDynamicArgs& d,
    std::uint32_t pos) {
    const std::uint32_t n = d.kv_mask_span_count;
    for (std::uint32_t i = 0u; i < n; ++i) {
        if (pos >= d.kv_mask_begin[i] && pos < d.kv_mask_end[i]) {
            return true;
        }
    }
    return false;
}

template <std::uint32_t kKBits>
__device__ void attn_split_rotg4_wmma_impl(const MuseMcuLayerNodeArgs* na) {
    using namespace shelf::kernel::detail::rotg4;
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const std::uint32_t rows = d.rows;
    const std::uint32_t lidx = na->layer_idx;
    const MuseGlimmerLayerDesc& l = d.layers[lidx];
    const std::uint32_t splits = (l.sliding_window != 0u) ? d.attn_splits_swa : d.attn_splits_global;
    if (splits == 0u) return;

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t lo = lane & 15u;
    const std::uint32_t hi = lane >> 4u;

    const std::uint32_t kv_heads = d.local_kv_heads;
    const std::uint32_t split = static_cast<std::uint32_t>(blockIdx.x) % splits;
    const std::uint32_t task = static_cast<std::uint32_t>(blockIdx.x) / splits;
    const std::uint32_t kv_head = (kv_heads == 1u) ? 0u : (task % kv_heads);
    const std::uint32_t row = (kv_heads == 1u) ? task : (task / kv_heads);
    if (row >= rows) return;

    __shared__ union {
        _Float16 q_lds[16][128];
        short v_lds[4][64][20];
        float merge[4][16][16];
    } s;
    __shared__ float s_m[4][16];
    __shared__ float s_l[4][16];

    const std::uint32_t slot = static_cast<std::uint32_t>(d.slots[row]);
    const bool is_swa = (l.swa_layer_index != UINT32_MAX) && (d.swa_ring_pages > 0u);
    const auto& rkv = is_swa ? d.swa_kv_rotg4 : d.kv_rotg4;
    const std::uint32_t* table =
        d.table.block_tables + static_cast<std::size_t>(slot) * d.table.block_table_stride;

    const bool is_c_slot = (slot == d.crystal_slot);
    const std::uint32_t g_off = (l.sliding_window == 0u) ? d.global_pos_offset : 0u;
    const std::uint32_t c_drop = (l.sliding_window == 0u && is_c_slot) ? d.crystal_global_drop : 0u;
    const std::uint32_t q_pos = static_cast<std::uint32_t>(d.positions[row]) + g_off - c_drop;
    std::uint32_t min_pos =
        (l.sliding_window != 0u && q_pos + 1u > l.sliding_window)
            ? (q_pos + 1u - l.sliding_window)
            : 0u;
    if (l.sliding_window != 0u && is_c_slot &&
        d.crystal_swa_floor > min_pos && d.crystal_swa_floor <= q_pos) {
        min_pos = d.crystal_swa_floor;
    }
    const bool has_tree = (d.has_tree_mask != 0u) &&
        (d.has_tree_mask_dev == nullptr || *d.has_tree_mask_dev != 0u);
    std::uint32_t visible = q_pos + 1u;
    std::uint32_t cend = 0u;
    std::uint32_t anc_beg = 0u;
    std::uint32_t anc_end = 0u;
    if (has_tree) {
        cend = ((d.tree_committed_end_rows != nullptr) ? d.tree_committed_end_rows[row] : d.tree_committed_end) + g_off;
        anc_beg = d.tree_anc_offsets[row];
        anc_end = d.tree_anc_offsets[row + 1u];
        visible = cend;
        for (std::uint32_t ai = anc_beg; ai < anc_end; ++ai) {
            const std::uint32_t av = d.tree_anc_positions[ai] + g_off + 1u;
            if (av > visible) visible = av;
        }
    }

    const bool use_qsa = (l.sliding_window == 0u) && !has_tree && d.rows == 1u &&
        d.qsa_active != 0u && d.qsa_fallback_flags != nullptr &&
        d.qsa_sel_page_counts != nullptr && d.qsa_sel_pages != nullptr &&
        l.global_layer_index < kMuseMcuQsaGlobalLayers &&
        d.qsa_fallback_flags[l.global_layer_index] == 0u &&
        d.qsa_sel_page_counts[l.global_layer_index] > 0u;
    const std::uint32_t page_count = use_qsa ? d.qsa_sel_page_counts[l.global_layer_index] : ((visible + 15u) >> 4u);
    const std::uint32_t min_page = use_qsa ? 0u : (min_pos >> 4u);
    const std::uint32_t active_pages = (page_count > min_page) ? (page_count - min_page) : 0u;
    const std::uint32_t pages_per_split = (active_pages + splits - 1u) / splits;
    const std::uint32_t pg_begin = min_page + split * pages_per_split;
    const std::uint32_t pg_end_raw = pg_begin + pages_per_split;
    const std::uint32_t pg_end = (pg_end_raw < page_count) ? pg_end_raw : page_count;

    if (pg_begin >= pg_end) {
        if (wave == 0u && hi == 0u) {
            const std::uint32_t global_qh = kv_head * kMuseMcuQPerKv + lo;
            const std::uint32_t part_idx = (row * kMuseMcuQHeads + global_qh) * splits + split;
            w.attn_m_part[part_idx] = -1e30f;
            w.attn_l_part[part_idx] = 0.0f;
        }
        return;
    }

    #pragma unroll
    for (std::uint32_t qi = 0u; qi < 4u; ++qi) {
        const std::uint32_t q_idx = qi * 4u + wave;
        const std::uint32_t global_qh = kv_head * kMuseMcuQPerKv + q_idx;
        const float4 q4 = *reinterpret_cast<const float4*>(
            &w.q_rot[row][global_qh * kMuseMcuHeadDim + lane * 4u]);
        s.q_lds[q_idx][lane * 4u + 0u] = static_cast<_Float16>(q4.x);
        s.q_lds[q_idx][lane * 4u + 1u] = static_cast<_Float16>(q4.y);
        s.q_lds[q_idx][lane * 4u + 2u] = static_cast<_Float16>(q4.z);
        s.q_lds[q_idx][lane * 4u + 3u] = static_cast<_Float16>(q4.w);
    }
    __syncthreads();

    f16x8_t q_frag[8];
    #pragma unroll
    for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
        const std::uint32_t d_base = ks * 16u;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            q_frag[ks][e] = s.q_lds[lo][d_base + hi * 4u + e];
            q_frag[ks][4u + e] = s.q_lds[lo][d_base + hi * 4u + 8u + e];
        }
    }
    __syncthreads();

    const std::uint32_t lut5_u32 = (kKBits == 5u) ? vector_live(static_cast<std::uint32_t>(kG5F16[lane])) : 0u;
    const std::uint32_t lut4_u32 = vector_live(static_cast<std::uint32_t>((lane < 16u) ? kG4F16[lane] : kM4OddF16[lane - 16u]));
    const int lut5_reg = static_cast<int>(lut5_u32);
    const int lut4_reg = static_cast<int>(lut4_u32);

    f32x8_t o_acc[8]{};
    float m_run = -1e30f;
    float l_run = 0.0f;

    const bool is_global = (l.sliding_window == 0u);
    const float scale_log2e =
        (is_global && d.global_attn_scale_mult != 1.0f)
            ? (d.sm_scale * d.global_attn_scale_mult * kLog2E)
            : (d.sm_scale * kLog2E);
    const float ach_bias_log2 =
        (is_global && d.ach_prompt_bias != 0.0f) ? (d.ach_prompt_bias * kLog2E) : 0.0f;
    const std::uint32_t vram_pages = (rkv.vram_num_pages != 0u) ? rkv.vram_num_pages : rkv.num_pages;
    const std::uint64_t vecs_per_layer = static_cast<std::uint64_t>(vram_pages) * 16u * kv_heads;
    const std::uint64_t layer_vec_base = static_cast<std::uint64_t>(l.kv_layer_index) * vecs_per_layer;
    const std::uint64_t host_vecs_per_layer = static_cast<std::uint64_t>(rkv.host_num_pages) * 16u * kv_heads;
    const std::uint64_t host_layer_vec_base = static_cast<std::uint64_t>(l.kv_layer_index) * host_vecs_per_layer;
    const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(kv_heads) * 128u;
    const std::uint64_t sink_elems_slot = static_cast<std::uint64_t>(rkv.sink_slot_tokens) * sink_elems_tok;
    const std::uint64_t sink_elems_layer = static_cast<std::uint64_t>(rkv.sink_slots) * sink_elems_slot;
    const std::uint64_t sink_layer_base = static_cast<std::uint64_t>(l.kv_layer_index) * sink_elems_layer;

    constexpr std::uint32_t kKSlotBytes = (kKBits == 5u) ? 88u : 72u;
    constexpr std::uint32_t kVSlotBytes = 72u;

    auto process_softmax_and_pf = [&](f32x8_t scores, float k_svec_lo, float v_svec_lo,
                                      std::uint32_t vis_mask, std::uint32_t ach_mask, f16x8_t& pf_out) {
        const float k_svec_scaled = k_svec_lo * scale_log2e;
        float vs_t[8];
        float m_tile = -1e30f;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t t_idx = hi * 8u + e;
            const float ks_t = __shfl(k_svec_scaled, static_cast<int>(t_idx), 32);
            vs_t[e] = __shfl(v_svec_lo, static_cast<int>(t_idx), 32);
            const bool tok_ok = ((vis_mask >> t_idx) & 1u) != 0u;
            float sc = scores[e] * ks_t;
            if (ach_mask != 0u && ((ach_mask >> t_idx) & 1u) != 0u) {
                sc += ach_bias_log2;
            }
            scores[e] = tok_ok ? sc : -1e30f;
            m_tile = fmaxf(m_tile, scores[e]);
        }
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));

        const float m_new = fmaxf(m_run, m_tile);
        const float alpha = (m_run > -1e29f)
            ? ((m_tile > -1e29f) ? ((m_new == m_run) ? 1.0f : device::fast_exp2_f32(m_run - m_new)) : 1.0f)
            : 0.0f;

        float l_sub = 0.0f;
        short p_h[8];
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const float p = (scores[e] > -1e29f) ? device::fast_exp2_f32(scores[e] - m_new) : 0.0f;
            l_sub += p;
            p_h[e] = __builtin_bit_cast(short, static_cast<_Float16>(p * vs_t[e]));
        }
        const float l_tile = l_sub + __shfl_xor(l_sub, 16, 32);
        l_run = l_run * alpha + l_tile;
        m_run = m_new;
        #pragma unroll
        for (std::uint32_t ns = 0u; ns < 8u; ++ns) {
            o_acc[ns] *= alpha;
        }
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            const int other = __shfl_xor(static_cast<int>(hi != 0u ? p_h[e] : p_h[e + 4u]), 16, 32);
            pf_out[e] = __builtin_bit_cast(_Float16, static_cast<short>(hi != 0u ? other : p_h[e]));
            pf_out[4u + e] = __builtin_bit_cast(_Float16, static_cast<short>(hi != 0u ? p_h[e + 4u] : other));
        }
    };

    auto process_quant_page = [&](const std::uint8_t* k_base_page, const std::uint8_t* v_base_page, bool tvis, std::uint32_t ach_mask) {
        const std::uint32_t vis_mask = static_cast<std::uint32_t>(__ballot(tvis)) & 0xFFFFu;
        if (vis_mask == 0u) return;
        const std::uint32_t first_valid = static_cast<std::uint32_t>(__ffs(vis_mask) - 1);
        const std::uint32_t safe_lo = tvis ? lo : first_valid;
        const std::uint64_t tok_vec = static_cast<std::uint64_t>(safe_lo) * kv_heads;
        const std::uint8_t* k_slot = k_base_page + tok_vec * kKSlotBytes;
        const std::uint8_t* v_slot = v_base_page + tok_vec * kVSlotBytes;

        const std::uint64_t khdr = load_rotg4_hdr(k_slot, kKSlotBytes);
        std::uint32_t kmsb[4]{};
        if constexpr (kKBits == 5u) {
            const uint2* mp2 = reinterpret_cast<const uint2*>(k_slot + 64u);
            const uint2 m0 = mp2[0];
            const uint2 m1 = mp2[1];
            kmsb[0] = m0.x;
            kmsb[1] = m0.y;
            kmsb[2] = m1.x;
            kmsb[3] = m1.y;
        }
        const std::uint32_t kmode = unpack_rotg4_mode(khdr);
        const float k_svec_lo = tvis ? unpack_rotg4_eff_svec(khdr) : 0.0f;
        _Float16 krg_f16[4];
        #pragma unroll
        for (std::uint32_t g = 0u; g < 4u; ++g) {
            krg_f16[g] = mcu_bits_to_f16(__half_as_ushort(
                make_rg_scale_f16(unpack_rotg4_rg(khdr, g), kmode)));
        }

        const std::uint64_t vhdr = load_rotg4_hdr(v_slot, kVSlotBytes);
        const float v_svec_lo = tvis ? unpack_rotg4_eff_svec(vhdr) : 0.0f;

        f32x8_t scores{};
        const std::uint32_t kmode_off = kmode << 4u;
        const uint2* kp2 = reinterpret_cast<const uint2*>(k_slot);
        #pragma unroll
        for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint2 kw_pair = kp2[ks];
            const std::uint32_t g = ks >> 1u;
            const f16x2_t rg2 = {krg_f16[g], krg_f16[g]};
            const std::uint32_t nib_a = (kw_pair.x >> (hi * 16u)) & 0xFFFFu;
            const std::uint32_t nib_b = (kw_pair.y >> (hi * 16u)) & 0xFFFFu;
            f16x8_t kf;
            if constexpr (kKBits == 5u) {
                const std::uint32_t m_word = kmsb[g];
                const std::uint32_t ma = (m_word >> (((ks & 1u) * 4u + hi) * 4u)) & 0xFu;
                const std::uint32_t mb = (m_word >> (((ks & 1u) * 4u + 2u + hi) * 4u)) & 0xFu;
                #pragma unroll
                for (std::uint32_t p = 0u; p < 2u; ++p) {
                    const std::uint32_t c0 = ((nib_a >> (p * 8u)) & 0xFu) | (((ma >> (p * 2u)) & 1u) << 4u);
                    const std::uint32_t c1 = ((nib_a >> (p * 8u + 4u)) & 0xFu) | (((ma >> (p * 2u + 1u)) & 1u) << 4u);
                    const f16x2_t v01 = f16x2_t{mcu_bits_to_f16(mcu_shfl_lut(lut5_reg, c0)),
                                                mcu_bits_to_f16(mcu_shfl_lut(lut5_reg, c1))} * rg2;
                    kf[p * 2u] = v01[0];
                    kf[p * 2u + 1u] = v01[1];
                }
                #pragma unroll
                for (std::uint32_t p = 0u; p < 2u; ++p) {
                    const std::uint32_t c0 = ((nib_b >> (p * 8u)) & 0xFu) | (((mb >> (p * 2u)) & 1u) << 4u);
                    const std::uint32_t c1 = ((nib_b >> (p * 8u + 4u)) & 0xFu) | (((mb >> (p * 2u + 1u)) & 1u) << 4u);
                    const f16x2_t v01 = f16x2_t{mcu_bits_to_f16(mcu_shfl_lut(lut5_reg, c0)),
                                                mcu_bits_to_f16(mcu_shfl_lut(lut5_reg, c1))} * rg2;
                    kf[4u + p * 2u] = v01[0];
                    kf[4u + p * 2u + 1u] = v01[1];
                }
            } else {
                #pragma unroll
                for (std::uint32_t p = 0u; p < 2u; ++p) {
                    const std::uint32_t c0 = ((nib_a >> (p * 8u)) & 0xFu) | kmode_off;
                    const std::uint32_t c1 = ((nib_a >> (p * 8u + 4u)) & 0xFu) | kmode_off;
                    const f16x2_t v01 = f16x2_t{mcu_bits_to_f16(mcu_shfl_lut(lut4_reg, c0)),
                                                mcu_bits_to_f16(mcu_shfl_lut(lut4_reg, c1))} * rg2;
                    kf[p * 2u] = v01[0];
                    kf[p * 2u + 1u] = v01[1];
                }
                #pragma unroll
                for (std::uint32_t p = 0u; p < 2u; ++p) {
                    const std::uint32_t c0 = ((nib_b >> (p * 8u)) & 0xFu) | kmode_off;
                    const std::uint32_t c1 = ((nib_b >> (p * 8u + 4u)) & 0xFu) | kmode_off;
                    const f16x2_t v01 = f16x2_t{mcu_bits_to_f16(mcu_shfl_lut(lut4_reg, c0)),
                                                mcu_bits_to_f16(mcu_shfl_lut(lut4_reg, c1))} * rg2;
                    kf[4u + p * 2u] = v01[0];
                    kf[4u + p * 2u + 1u] = v01[1];
                }
            }
            scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, q_frag[ks], scores);
        }

        f16x8_t pf;
        process_softmax_and_pf(scores, k_svec_lo, v_svec_lo, vis_mask, ach_mask, pf);

        const std::uint32_t vmode = unpack_rotg4_mode(vhdr);
        const std::uint32_t vmode_off = vmode << 4u;
        #pragma unroll
        for (std::uint32_t h = 0u; h < 2u; ++h) {
            const uint2* vp = reinterpret_cast<const uint2*>(v_slot + h * 32u + hi * 16u);
            const uint2 va = vp[0];
            const uint2 vb = vp[1];
            const std::uint32_t vw[4] = {va.x, va.y, vb.x, vb.y};
            const _Float16 vrg = mcu_bits_to_f16(__half_as_ushort(
                make_rg_scale_f16(unpack_rotg4_rg(vhdr, h * 2u + hi), vmode)));
            const f16x2_t rg2 = {vrg, vrg};
            #pragma unroll
            for (std::uint32_t widx = 0u; widx < 4u; ++widx) {
                const std::uint32_t word = vw[widx];
                #pragma unroll
                for (std::uint32_t p = 0u; p < 4u; ++p) {
                    const std::uint32_t c0 = ((word >> (p * 8u)) & 0xFu) | vmode_off;
                    const std::uint32_t c1 = ((word >> (p * 8u + 4u)) & 0xFu) | vmode_off;
                    const f16x2_t v01 = f16x2_t{mcu_bits_to_f16(mcu_shfl_lut(lut4_reg, c0)),
                                                mcu_bits_to_f16(mcu_shfl_lut(lut4_reg, c1))} * rg2;
                    const _Float16 v0 = v01[0];
                    const _Float16 v1 = v01[1];
                    s.v_lds[wave][hi * 32u + widx * 8u + p * 2u][lo] = __builtin_bit_cast(short, v0);
                    s.v_lds[wave][hi * 32u + widx * 8u + p * 2u + 1u][lo] = __builtin_bit_cast(short, v1);
                }
            }
            mcu_wave_lds_fence();
            #pragma unroll
            for (std::uint32_t ns = 0u; ns < 4u; ++ns) {
                const short* vrow = &s.v_lds[wave][ns * 16u + lo][0];
                const uint2 v_a = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
                const uint2 v_b = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
                const f16x8_t vf = __builtin_bit_cast(f16x8_t, make_uint4(v_a.x, v_a.y, v_b.x, v_b.y));
                o_acc[h * 4u + ns] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf, o_acc[h * 4u + ns]);
            }
            mcu_wave_lds_fence();
        }
    };

    auto process_sink_page = [&](std::uint32_t sid, bool tvis, std::uint32_t ach_mask) {
        const std::uint32_t vis_mask = static_cast<std::uint32_t>(__ballot(tvis)) & 0xFFFFu;
        if (vis_mask == 0u) return;
        const std::uint64_t soff_base = sink_layer_base +
            static_cast<std::uint64_t>(sid) * sink_elems_slot +
            static_cast<std::uint64_t>(lo) * sink_elems_tok +
            static_cast<std::uint64_t>(kv_head) * 128u;
        f32x8_t scores{};
        #pragma unroll
        for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
            f16x8_t kf{};
            if (tvis) {
                const std::uint16_t* kp = rkv.k_sink_pool + soff_base + ks * 16u + hi * 4u;
                const uint2 ka = *reinterpret_cast<const uint2*>(kp);
                const uint2 kb = *reinterpret_cast<const uint2*>(kp + 8u);
                kf = __builtin_bit_cast(f16x8_t, make_uint4(ka.x, ka.y, kb.x, kb.y));
            }
            scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, q_frag[ks], scores);
        }
        f16x8_t pf;
        process_softmax_and_pf(scores, tvis ? 1.0f : 0.0f, tvis ? 1.0f : 0.0f, vis_mask, ach_mask, pf);
        #pragma unroll
        for (std::uint32_t h = 0u; h < 2u; ++h) {
            if (tvis) {
                const std::uint16_t* vp = rkv.v_sink_pool + soff_base + h * 64u + hi * 32u;
                #pragma unroll
                for (std::uint32_t di = 0u; di < 32u; ++di) {
                    s.v_lds[wave][hi * 32u + di][lo] = static_cast<short>(vp[di]);
                }
            } else {
                #pragma unroll
                for (std::uint32_t di = 0u; di < 32u; ++di) {
                    s.v_lds[wave][hi * 32u + di][lo] = 0;
                }
            }
            mcu_wave_lds_fence();
            #pragma unroll
            for (std::uint32_t ns = 0u; ns < 4u; ++ns) {
                const short* vrow = &s.v_lds[wave][ns * 16u + lo][0];
                const uint2 va = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
                const uint2 vb = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
                const f16x8_t vf = __builtin_bit_cast(f16x8_t, make_uint4(va.x, va.y, vb.x, vb.y));
                o_acc[h * 4u + ns] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf, o_acc[h * 4u + ns]);
            }
            mcu_wave_lds_fence();
        }
    };

    const std::uint32_t* qsa_pages_layer = use_qsa
        ? (d.qsa_sel_pages + static_cast<std::size_t>(l.global_layer_index) * kMuseMcuQsaMaxSelPages)
        : nullptr;
    for (std::uint32_t pg_idx = pg_begin + wave; pg_idx < pg_end; pg_idx += 4u) {
        const std::uint32_t pg = use_qsa ? qsa_pages_layer[pg_idx] : pg_idx;
        const std::uint32_t phys = is_swa
            ? (slot * d.swa_ring_pages + (pg % d.swa_ring_pages))
            : ((pg < d.table.block_table_stride) ? static_cast<std::uint32_t>(table[pg]) : UINT32_MAX);
        if (phys >= rkv.num_pages) {
            if (lane == 0u && d.error_word != nullptr) atomicOr(d.error_word, 1u);
            continue;
        }
        const std::uint32_t page_start = pg << 4u;
        const std::uint32_t pos = page_start + lo;
        bool tvis = false;
        if (!has_tree) {
            tvis = (pos >= min_pos) && (pos < visible);
        } else if (pos >= min_pos) {
            if (pos < cend) {
                tvis = true;
            } else {
                for (std::uint32_t ai = anc_beg; ai < anc_end; ++ai) {
                    if (d.tree_anc_positions[ai] + g_off == pos) {
                        tvis = true;
                        break;
                    }
                }
            }
        }
        if (tvis && is_global && d.kv_mask_span_count != 0u && muse_kv_pos_masked(d, pos)) {
            tvis = false;
        }
        const std::uint32_t ach_mask =
            (ach_bias_log2 != 0.0f && page_start < d.ach_prompt_end)
                ? (static_cast<std::uint32_t>(__ballot(pos < d.ach_prompt_end)) & 0xFFFFu)
                : 0u;
        const std::uint32_t sid =
            (rkv.format.sink_tokens > 0u && page_start < rkv.format.sink_tokens &&
             rkv.page_sink_ids != nullptr && rkv.sink_slots > 0u &&
             rkv.k_sink_pool != nullptr && rkv.v_sink_pool != nullptr)
                ? rkv.page_sink_ids[phys]
                : 0xFFFFFFFFu;
        if (sid < rkv.sink_slots) {
            process_sink_page(sid, tvis, ach_mask);
        } else {
            const bool is_host =
                (rkv.k_host_pool != nullptr && rkv.v_host_pool != nullptr && phys >= vram_pages);
            const std::uint32_t local_phys = is_host ? (phys - vram_pages) : phys;
            const std::uint64_t page_vec = (is_host ? host_layer_vec_base : layer_vec_base) +
                static_cast<std::uint64_t>(local_phys) * 16u * kv_heads + kv_head;
            const std::uint8_t* k_base_page =
                (is_host ? rkv.k_host_pool : rkv.k_pool) + page_vec * kKSlotBytes;
            const std::uint8_t* v_base_page =
                (is_host ? rkv.v_host_pool : rkv.v_pool) + page_vec * kVSlotBytes;
            process_quant_page(k_base_page, v_base_page, tvis, ach_mask);
        }
    }

    const float m_log2 = (l_run > 0.0f && m_run > -1e29f) ? m_run : -1e30f;
    if (hi == 0u) {
        s_m[wave][lo] = m_log2;
        s_l[wave][lo] = l_run;
    }
    __syncthreads();

    float m_g = -1e30f;
    #pragma unroll
    for (std::uint32_t widx = 0u; widx < 4u; ++widx) {
        if (s_l[widx][lo] > 0.0f && s_m[widx][lo] > -1e29f) {
            m_g = fmaxf(m_g, s_m[widx][lo]);
        }
    }
    const float w_self = (l_run > 0.0f && m_g > -1e29f)
        ? device::fast_exp2_f32(m_log2 - m_g)
        : 0.0f;

    if (wave == 0u && hi == 0u) {
        float l_g = 0.0f;
        #pragma unroll
        for (std::uint32_t widx = 0u; widx < 4u; ++widx) {
            if (s_l[widx][lo] > 0.0f && s_m[widx][lo] > -1e29f) {
                l_g += s_l[widx][lo] * device::fast_exp2_f32(s_m[widx][lo] - m_g);
            }
        }
        const std::uint32_t global_qh = kv_head * kMuseMcuQPerKv + lo;
        const std::uint32_t part_idx = (row * kMuseMcuQHeads + global_qh) * splits + split;
        w.attn_m_part[part_idx] = (l_g > 0.0f) ? m_g : -1e30f;
        w.attn_l_part[part_idx] = l_g;
    }

    #pragma unroll
    for (std::uint32_t ns = 0u; ns < 8u; ++ns) {
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            s.merge[wave][lo][hi * 8u + e] = o_acc[ns][e] * w_self;
        }
        __syncthreads();
        #pragma unroll
        for (std::uint32_t pass = 0u; pass < 2u; ++pass) {
            const std::uint32_t idx = tid + pass * 128u;
            const std::uint32_t q_local = idx >> 4u;
            const std::uint32_t d_in_16 = idx & 15u;
            const float total = s.merge[0][q_local][d_in_16] +
                                s.merge[1][q_local][d_in_16] +
                                s.merge[2][q_local][d_in_16] +
                                s.merge[3][q_local][d_in_16];
            const std::uint32_t global_qh = kv_head * kMuseMcuQPerKv + q_local;
            const std::uint32_t part_idx = (row * kMuseMcuQHeads + global_qh) * splits + split;
            w.attn_out_part[part_idx][ns * 16u + d_in_16] = total;
        }
        __syncthreads();
    }
}

template <std::uint32_t kKBits>
__device__ void attn_verify_rotg4_wmma_impl(const MuseMcuLayerNodeArgs* na) {
    using shelf::kernel::detail::rotg4::kG4F16;
    using shelf::kernel::detail::rotg4::kG5F16;
    using shelf::kernel::detail::rotg4::kM4OddF16;
    using shelf::kernel::detail::rotg4::load_rotg4_hdr;
    using shelf::kernel::detail::rotg4::make_rg_scale_f16;
    using shelf::kernel::detail::rotg4::unpack_rotg4_eff_svec;
    using shelf::kernel::detail::rotg4::unpack_rotg4_mode;
    using shelf::kernel::detail::rotg4::unpack_rotg4_rg;

    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const bool is_swa = (l.sliding_window != 0u && d.swa_ring_pages > 0u);
    const std::uint32_t splits = (l.sliding_window != 0u) ? d.attn_splits_swa : d.attn_splits_global;
    if (splits == 0u || d.verify_group_count == 0u) return;

    const std::uint32_t kv_heads = d.local_kv_heads;
    const std::uint32_t b = blockIdx.x;
    const std::uint32_t split = b % splits;
    const std::uint32_t rem = b / splits;
    const std::uint32_t kv_head = (kv_heads == 1u) ? 0u : (rem & 1u);
    const std::uint32_t grp = (kv_heads == 1u) ? rem : (rem >> 1u);
    if (grp >= d.verify_group_count) return;

    const std::uint32_t row_begin = static_cast<std::uint32_t>(d.verify_group_row_begin[grp]);
    const std::uint32_t row_count = static_cast<std::uint32_t>(d.verify_group_row_count[grp]);
    if (row_count == 0u || row_begin >= d.rows) return;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t col = lane & 15u;
    const std::uint32_t hi = lane >> 4u;

    const bool active_wave = (wave < row_count) && ((row_begin + wave) < d.rows);
    const std::uint32_t row = active_wave ? (row_begin + wave) : row_begin;
    const std::uint32_t global_qh = kv_head * kMuseMcuQPerKv + col;

    const std::uint32_t slot = d.slots[row_begin];
    const state::PagedKVPoolRotG4View& rkv = is_swa ? d.swa_kv_rotg4 : d.kv_rotg4;
    if (!is_swa && slot >= d.table.max_sequences) {
        if (tid == 0u && d.error_word != nullptr) atomicOr(d.error_word, 1u);
        return;
    }
    const std::uint32_t* table = is_swa
        ? nullptr
        : (d.table.block_tables + static_cast<std::size_t>(slot) * d.table.block_table_stride);

    const bool is_c_slot = (slot == d.crystal_slot);
    const std::uint32_t g_off = (l.sliding_window == 0u) ? d.global_pos_offset : 0u;
    const std::uint32_t c_drop = (l.sliding_window == 0u && is_c_slot) ? d.crystal_global_drop : 0u;
    const std::uint32_t raw_first = d.positions[row_begin] + g_off;
    std::uint32_t min_row_pos = (raw_first >= c_drop) ? (raw_first - c_drop) : 0u;
    std::uint32_t max_row_pos = min_row_pos;
    for (std::uint32_t r = 1u; r < row_count; ++r) {
        if ((row_begin + r) >= d.rows) break;
        const std::uint32_t raw_rp = d.positions[row_begin + r] + g_off;
        const std::uint32_t rp = (raw_rp >= c_drop) ? (raw_rp - c_drop) : 0u;
        if (rp < min_row_pos) min_row_pos = rp;
        if (rp > max_row_pos) max_row_pos = rp;
    }

    const std::uint32_t group_max_visible = max_row_pos + 1u;
    std::uint32_t group_min_pos =
        (l.sliding_window != 0u && (min_row_pos + 1u) > l.sliding_window)
            ? ((min_row_pos + 1u) - l.sliding_window)
            : 0u;
    if (l.sliding_window != 0u && is_c_slot &&
        d.crystal_swa_floor > group_min_pos && d.crystal_swa_floor <= max_row_pos) {
        group_min_pos = d.crystal_swa_floor;
    }
    const std::uint32_t page_count = (group_max_visible + 15u) >> 4u;
    const std::uint32_t min_page = group_min_pos >> 4u;
    const std::uint32_t active_pages = (page_count > min_page) ? (page_count - min_page) : 0u;
    const std::uint32_t pages_per_split = (active_pages + splits - 1u) / splits;
    const std::uint32_t pg_begin = min_page + split * pages_per_split;
    const std::uint32_t pg_end_raw = pg_begin + pages_per_split;
    const std::uint32_t pg_end = (pg_end_raw < page_count) ? pg_end_raw : page_count;

    if (pg_begin >= pg_end) {
        if (active_wave && hi == 0u) {
            const std::uint32_t part_idx = (row * kMuseMcuQHeads + global_qh) * splits + split;
            w.attn_m_part[part_idx] = -1e30f;
            w.attn_l_part[part_idx] = 0.0f;
        }
        return;
    }

    __shared__ short keys[16][136];
    __shared__ short values[128][20];
    __shared__ float key_scale[16];
    __shared__ float value_scale[16];

    const std::uint32_t raw_row_pos = d.positions[row] + g_off;
    const std::uint32_t row_pos = (raw_row_pos >= c_drop) ? (raw_row_pos - c_drop) : 0u;
    const std::uint32_t visible = row_pos + 1u;
    std::uint32_t row_min_pos =
        (l.sliding_window != 0u && visible > l.sliding_window) ? (visible - l.sliding_window) : 0u;
    if (l.sliding_window != 0u && is_c_slot &&
        d.crystal_swa_floor > row_min_pos && d.crystal_swa_floor <= row_pos) {
        row_min_pos = d.crystal_swa_floor;
    }
    const bool has_tree =
        (d.has_tree_mask != 0u && d.tree_anc_offsets != nullptr && d.tree_anc_positions != nullptr &&
         (d.has_tree_mask_dev == nullptr || *d.has_tree_mask_dev != 0u));
    const std::uint32_t raw_cend =
        ((d.tree_committed_end_rows != nullptr) ? d.tree_committed_end_rows[row] : d.tree_committed_end) + g_off;
    const std::uint32_t cend = (raw_cend >= c_drop) ? (raw_cend - c_drop) : 0u;
    const std::uint32_t anc_beg = has_tree ? d.tree_anc_offsets[row] : 0u;
    const std::uint32_t anc_end = has_tree ? d.tree_anc_offsets[row + 1u] : 0u;

    f16x8_t q_frag[8];
    f32x8_t o_acc[8]{};
    if (active_wave) {
        const float* q_ptr = &w.q_rot[row][global_qh * kMuseMcuHeadDim];
        #pragma unroll
        for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
            const std::uint32_t d_base = ks * 16u + hi * 4u;
            const float4 qa = *reinterpret_cast<const float4*>(q_ptr + d_base);
            const float4 qb = *reinterpret_cast<const float4*>(q_ptr + d_base + 8u);
            q_frag[ks][0] = static_cast<_Float16>(qa.x);
            q_frag[ks][1] = static_cast<_Float16>(qa.y);
            q_frag[ks][2] = static_cast<_Float16>(qa.z);
            q_frag[ks][3] = static_cast<_Float16>(qa.w);
            q_frag[ks][4] = static_cast<_Float16>(qb.x);
            q_frag[ks][5] = static_cast<_Float16>(qb.y);
            q_frag[ks][6] = static_cast<_Float16>(qb.z);
            q_frag[ks][7] = static_cast<_Float16>(qb.w);
        }
    }

    const std::uint32_t lut5_u32 = (kKBits == 5u) ? vector_live(static_cast<std::uint32_t>(kG5F16[lane])) : 0u;
    const std::uint32_t lut4_u32 = vector_live(static_cast<std::uint32_t>((lane < 16u) ? kG4F16[lane] : kM4OddF16[lane - 16u]));
    const int lut5_reg = static_cast<int>(lut5_u32);
    const int lut4_reg = static_cast<int>(lut4_u32);

    float m_run = -1e30f;
    float l_run = 0.0f;

    const bool is_global = (l.sliding_window == 0u);
    const float scale_log2e =
        (is_global && d.global_attn_scale_mult != 1.0f)
            ? (d.sm_scale * d.global_attn_scale_mult * kLog2E)
            : (d.sm_scale * kLog2E);
    const float ach_bias_log2 =
        (is_global && d.ach_prompt_bias != 0.0f) ? (d.ach_prompt_bias * kLog2E) : 0.0f;
    const std::uint32_t vram_pages = (rkv.vram_num_pages != 0u) ? rkv.vram_num_pages : rkv.num_pages;
    const std::uint64_t vecs_per_layer = static_cast<std::uint64_t>(vram_pages) * 16u * kv_heads;
    const std::uint64_t layer_vec_base = static_cast<std::uint64_t>(l.kv_layer_index) * vecs_per_layer;
    const std::uint64_t host_vecs_per_layer = static_cast<std::uint64_t>(rkv.host_num_pages) * 16u * kv_heads;
    const std::uint64_t host_layer_vec_base = static_cast<std::uint64_t>(l.kv_layer_index) * host_vecs_per_layer;
    const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(kv_heads) * 128u;
    const std::uint64_t sink_elems_slot = static_cast<std::uint64_t>(rkv.sink_slot_tokens) * sink_elems_tok;
    const std::uint64_t sink_elems_layer = static_cast<std::uint64_t>(rkv.sink_slots) * sink_elems_slot;
    const std::uint64_t sink_layer_base = static_cast<std::uint64_t>(l.kv_layer_index) * sink_elems_layer;

    constexpr std::uint32_t kKSlotBytes = (kKBits == 5u) ? 88u : 72u;
    constexpr std::uint32_t kVSlotBytes = 72u;

    const std::uint32_t load_tok = tid >> 4u;
    const std::uint32_t load_dim = (tid & 15u) * 8u;
    const std::uint32_t load_g = load_dim >> 5u;

    for (std::uint32_t pg = pg_begin; pg < pg_end; ++pg) {
        const std::uint32_t phys = is_swa
            ? (slot * d.swa_ring_pages + (pg % d.swa_ring_pages))
            : ((pg < d.table.block_table_stride) ? static_cast<std::uint32_t>(table[pg]) : UINT32_MAX);
        if (phys >= rkv.num_pages) {
            if (tid == 0u && d.error_word != nullptr) atomicOr(d.error_word, 1u);
            continue;
        }
        const std::uint32_t page_start = pg << 4u;
        const std::uint32_t max_tok_in_pg = max_row_pos - page_start;
        const std::uint32_t source_tok = (load_tok < max_tok_in_pg) ? load_tok : max_tok_in_pg;

        const std::uint32_t sid =
            (rkv.format.sink_tokens > 0u && page_start < rkv.format.sink_tokens &&
             rkv.page_sink_ids != nullptr && rkv.sink_slots > 0u &&
             rkv.k_sink_pool != nullptr && rkv.v_sink_pool != nullptr)
                ? rkv.page_sink_ids[phys]
                : 0xFFFFFFFFu;

        if (sid < rkv.sink_slots) {
            const std::uint64_t soff =
                sink_layer_base +
                static_cast<std::uint64_t>(sid) * sink_elems_slot +
                static_cast<std::uint64_t>(source_tok) * sink_elems_tok +
                static_cast<std::uint64_t>(kv_head) * 128u +
                load_dim;
            const uint4 ks4 = *reinterpret_cast<const uint4*>(rkv.k_sink_pool + soff);
            *reinterpret_cast<uint4*>(keys[load_tok] + load_dim) = ks4;
            short vs8[8];
            *reinterpret_cast<uint4*>(vs8) = *reinterpret_cast<const uint4*>(rkv.v_sink_pool + soff);
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                values[load_dim + e][load_tok] = vs8[e];
            }
            if (load_dim == 0u) {
                key_scale[load_tok] = scale_log2e;
                value_scale[load_tok] = 1.0f;
            }
        } else {
            const bool is_host =
                (rkv.k_host_pool != nullptr && rkv.v_host_pool != nullptr && phys >= vram_pages);
            const std::uint32_t local_phys = is_host ? (phys - vram_pages) : phys;
            const std::uint64_t vec = (is_host ? host_layer_vec_base : layer_vec_base) +
                (static_cast<std::uint64_t>(local_phys) * 16u + source_tok) * kv_heads + kv_head;
            {
                const std::uint8_t* ks =
                    (is_host ? rkv.k_host_pool : rkv.k_pool) + vec * kKSlotBytes;
                const std::uint64_t khdr = load_rotg4_hdr(ks, kKSlotBytes);
                const std::uint32_t kmode = unpack_rotg4_mode(khdr);
                const _Float16 krg = mcu_bits_to_f16(__half_as_ushort(
                    make_rg_scale_f16(unpack_rotg4_rg(khdr, load_g), kmode)));
                const f16x2_t krg2 = {krg, krg};
                const std::uint32_t kw4 = reinterpret_cast<const std::uint32_t*>(ks)[load_dim >> 3u];
                short k_out[8];
                if constexpr (kKBits == 5u) {
                    const std::uint32_t msb_w = reinterpret_cast<const std::uint32_t*>(ks + 64u)[load_g];
                    const std::uint32_t msb8 = (msb_w >> (load_dim & 31u)) & 0xFFu;
                    #pragma unroll
                    for (std::uint32_t p = 0u; p < 4u; ++p) {
                        const std::uint32_t c0 = ((kw4 >> (p * 8u)) & 0xFu) | (((msb8 >> (p * 2u)) & 1u) << 4u);
                        const std::uint32_t c1 = ((kw4 >> (p * 8u + 4u)) & 0xFu) | (((msb8 >> (p * 2u + 1u)) & 1u) << 4u);
                        const f16x2_t v01 = f16x2_t{mcu_bits_to_f16(mcu_shfl_lut(lut5_reg, c0)),
                                                    mcu_bits_to_f16(mcu_shfl_lut(lut5_reg, c1))} * krg2;
                        const _Float16 v0 = v01[0];
                        const _Float16 v1 = v01[1];
                        k_out[p * 2u] = __builtin_bit_cast(short, v0);
                        k_out[p * 2u + 1u] = __builtin_bit_cast(short, v1);
                    }
                } else {
                    const std::uint32_t kmode_off = kmode << 4u;
                    #pragma unroll
                    for (std::uint32_t p = 0u; p < 4u; ++p) {
                        const std::uint32_t c0 = ((kw4 >> (p * 8u)) & 0xFu) | kmode_off;
                        const std::uint32_t c1 = ((kw4 >> (p * 8u + 4u)) & 0xFu) | kmode_off;
                        const f16x2_t v01 = f16x2_t{mcu_bits_to_f16(mcu_shfl_lut(lut4_reg, c0)),
                                                    mcu_bits_to_f16(mcu_shfl_lut(lut4_reg, c1))} * krg2;
                        const _Float16 v0 = v01[0];
                        const _Float16 v1 = v01[1];
                        k_out[p * 2u] = __builtin_bit_cast(short, v0);
                        k_out[p * 2u + 1u] = __builtin_bit_cast(short, v1);
                    }
                }
                __builtin_memcpy(keys[load_tok] + load_dim, k_out, 16u);
                if (load_dim == 0u) {
                    key_scale[load_tok] = unpack_rotg4_eff_svec(khdr) * scale_log2e;
                }
            }
            {
                const std::uint8_t* vs =
                    (is_host ? rkv.v_host_pool : rkv.v_pool) + vec * kVSlotBytes;
                const std::uint64_t vhdr = load_rotg4_hdr(vs, kVSlotBytes);
                const std::uint32_t vmode = unpack_rotg4_mode(vhdr);
                const _Float16 vrg = mcu_bits_to_f16(__half_as_ushort(
                    make_rg_scale_f16(unpack_rotg4_rg(vhdr, load_g), vmode)));
                const f16x2_t vrg2 = {vrg, vrg};
                const std::uint32_t vw4 = reinterpret_cast<const std::uint32_t*>(vs)[load_dim >> 3u];
                const std::uint32_t vmode_off = vmode << 4u;
                #pragma unroll
                for (std::uint32_t p = 0u; p < 4u; ++p) {
                    const std::uint32_t c0 = ((vw4 >> (p * 8u)) & 0xFu) | vmode_off;
                    const std::uint32_t c1 = ((vw4 >> (p * 8u + 4u)) & 0xFu) | vmode_off;
                    const f16x2_t v01 = f16x2_t{mcu_bits_to_f16(mcu_shfl_lut(lut4_reg, c0)),
                                                mcu_bits_to_f16(mcu_shfl_lut(lut4_reg, c1))} * vrg2;
                    const _Float16 v0 = v01[0];
                    const _Float16 v1 = v01[1];
                    values[load_dim + p * 2u][load_tok] = __builtin_bit_cast(short, v0);
                    values[load_dim + p * 2u + 1u][load_tok] = __builtin_bit_cast(short, v1);
                }
                if (load_dim == 0u) {
                    value_scale[load_tok] = unpack_rotg4_eff_svec(vhdr);
                }
            }
        }
        __syncthreads();

        if (active_wave) {
            f32x8_t scores{};
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
                const short* krow = &keys[col][ks * 16u];
                const uint2 ka = *reinterpret_cast<const uint2*>(krow + hi * 4u);
                const uint2 kb = *reinterpret_cast<const uint2*>(krow + hi * 4u + 8u);
                const f16x8_t kf = __builtin_bit_cast(f16x8_t, make_uint4(ka.x, ka.y, kb.x, kb.y));
                scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, q_frag[ks], scores);
            }

            const bool check_tree = has_tree && (page_start + 15u >= cend);
            float m_tile = -1e30f;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                const std::uint32_t t = hi * 8u + e;
                const std::uint32_t pos = page_start + t;
                bool tok_ok = false;
                if (pos >= row_min_pos) {
                    if (!check_tree) {
                        tok_ok = has_tree ? (pos < cend) : (pos < visible);
                    } else if (pos < cend) {
                        tok_ok = true;
                    } else {
                        for (std::uint32_t ai = anc_beg; ai < anc_end; ++ai) {
                            const std::uint32_t raw_ap = d.tree_anc_positions[ai] + g_off;
                            const std::uint32_t ap = (raw_ap >= c_drop) ? (raw_ap - c_drop) : 0u;
                            if (ap == pos) {
                                tok_ok = true;
                                break;
                            }
                        }
                    }
                }
                if (tok_ok && is_global && d.kv_mask_span_count != 0u && muse_kv_pos_masked(d, pos)) {
                    tok_ok = false;
                }
                float sc = scores[e] * key_scale[t];
                if (tok_ok && ach_bias_log2 != 0.0f && pos < d.ach_prompt_end) {
                    sc += ach_bias_log2;
                }
                scores[e] = tok_ok ? sc : -1e30f;
                m_tile = fmaxf(m_tile, scores[e]);
            }
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));

            const float m_new = fmaxf(m_run, m_tile);
            const float alpha = (m_run > -1e29f)
                ? ((m_tile > -1e29f) ? ((m_new == m_run) ? 1.0f : device::fast_exp2_f32(m_run - m_new)) : 1.0f)
                : 0.0f;

            float l_sub = 0.0f;
            short p_h[8];
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                const std::uint32_t t = hi * 8u + e;
                const float p = (scores[e] > -1e29f) ? device::fast_exp2_f32(scores[e] - m_new) : 0.0f;
                l_sub += p;
                p_h[e] = __builtin_bit_cast(short, static_cast<_Float16>(p * value_scale[t]));
            }
            const float l_tile = l_sub + __shfl_xor(l_sub, 16, 32);
            l_run = l_run * alpha + l_tile;
            m_run = m_new;

            f16x8_t pf;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                const int other = __shfl_xor(static_cast<int>(hi != 0u ? p_h[e] : p_h[e + 4u]), 16, 32);
                pf[e] = __builtin_bit_cast(_Float16, static_cast<short>(hi != 0u ? other : p_h[e]));
                pf[4u + e] = __builtin_bit_cast(_Float16, static_cast<short>(hi != 0u ? p_h[e + 4u] : other));
            }

            #pragma unroll
            for (std::uint32_t ns = 0u; ns < 8u; ++ns) {
                const short* vrow = &values[ns * 16u + col][0];
                const uint2 va = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
                const uint2 vb = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
                const f16x8_t vf = __builtin_bit_cast(f16x8_t, make_uint4(va.x, va.y, vb.x, vb.y));
                o_acc[ns] *= alpha;
                o_acc[ns] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf, o_acc[ns]);
            }
        }
        __syncthreads();
    }

    if (!active_wave) return;
    const std::uint32_t part_idx = (row * kMuseMcuQHeads + global_qh) * splits + split;
    if (hi == 0u) {
        w.attn_m_part[part_idx] = (l_run > 0.0f && m_run > -1e29f) ? m_run : -1e30f;
        w.attn_l_part[part_idx] = l_run;
    }
    #pragma unroll
    for (std::uint32_t ns = 0u; ns < 8u; ++ns) {
        float* dst = &w.attn_out_part[part_idx][ns * 16u + hi * 8u];
        *reinterpret_cast<float4*>(dst) = make_float4(o_acc[ns][0], o_acc[ns][1], o_acc[ns][2], o_acc[ns][3]);
        *reinterpret_cast<float4*>(dst + 4u) = make_float4(o_acc[ns][4], o_acc[ns][5], o_acc[ns][6], o_acc[ns][7]);
    }
}

__device__ void attn_split_bf16_impl(const MuseMcuLayerNodeArgs* na) {
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const std::uint32_t rows = d.rows;
    const std::uint32_t lidx = na->layer_idx;
    const MuseGlimmerLayerDesc& l = d.layers[lidx];
    const std::uint32_t splits = (l.sliding_window != 0u) ? d.attn_splits_swa : d.attn_splits_global;
    if (splits == 0u) return;

    const std::uint32_t b = blockIdx.x;
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;

    const std::uint32_t kv_heads = d.local_kv_heads;
    const std::uint32_t split = b % splits;
    const std::uint32_t rem0 = b / splits;
    const std::uint32_t q_half = rem0 & 1u;
    const std::uint32_t rem1 = rem0 >> 1u;
    const std::uint32_t kvh = (kv_heads == 1u) ? 0u : (rem1 & 1u);
    const std::uint32_t m = (kv_heads == 1u) ? rem1 : (rem1 >> 1u);
    if (m >= rows) return;

    const std::uint32_t qh = kvh * kMuseMcuQPerKv + q_half * 8u + wave;
    const std::uint32_t part_idx = (m * kMuseMcuQHeads + qh) * splits + split;

    const std::uint32_t slot = static_cast<std::uint32_t>(d.slots[m]);
    const bool is_c_slot = (slot == d.crystal_slot);
    const std::uint32_t g_off = (l.sliding_window == 0u) ? d.global_pos_offset : 0u;
    const std::uint32_t c_drop = (l.sliding_window == 0u && is_c_slot) ? d.crystal_global_drop : 0u;
    const std::uint32_t pm = static_cast<std::uint32_t>(d.positions[m]) + g_off - c_drop;
    std::uint32_t rmin =
        (l.sliding_window > 0u && pm >= l.sliding_window) ? (pm - l.sliding_window + 1u) : 0u;
    if (l.sliding_window > 0u && is_c_slot &&
        d.crystal_swa_floor > rmin && d.crystal_swa_floor <= pm) {
        rmin = d.crystal_swa_floor;
    }
    const bool has_tree = (d.has_tree_mask != 0u) &&
        (d.has_tree_mask_dev == nullptr || *d.has_tree_mask_dev != 0u);
    std::uint32_t max_vis_tokens = pm + 1u;
    std::uint32_t cend = 0u;
    std::uint32_t anc_beg = 0u;
    std::uint32_t anc_end = 0u;
    if (has_tree) {
        cend = ((d.tree_committed_end_rows != nullptr) ? d.tree_committed_end_rows[m] : d.tree_committed_end) + g_off;
        anc_beg = d.tree_anc_offsets[m];
        anc_end = d.tree_anc_offsets[m + 1u];
        max_vis_tokens = cend;
        for (std::uint32_t ai = anc_beg; ai < anc_end; ++ai) {
            const std::uint32_t av = d.tree_anc_positions[ai] + g_off + 1u;
            if (av > max_vis_tokens) max_vis_tokens = av;
        }
    }

    const bool use_qsa = (l.sliding_window == 0u) && !has_tree && d.rows == 1u &&
        d.qsa_active != 0u && d.qsa_fallback_flags != nullptr &&
        d.qsa_sel_page_counts != nullptr && d.qsa_sel_pages != nullptr &&
        l.global_layer_index < kMuseMcuQsaGlobalLayers &&
        d.qsa_fallback_flags[l.global_layer_index] == 0u &&
        d.qsa_sel_page_counts[l.global_layer_index] > 0u;
    const std::uint32_t total_vis_pages = (max_vis_tokens + kPageTokens - 1u) / kPageTokens;
    const std::uint32_t first_page = rmin / kPageTokens;
    const std::uint32_t vis_pages_span = use_qsa
        ? d.qsa_sel_page_counts[l.global_layer_index]
        : ((total_vis_pages > first_page) ? (total_vis_pages - first_page) : 0u);

    if (split >= vis_pages_span) {
        if (lane == 0u) {
            w.attn_m_part[part_idx] = -1e30f;
            w.attn_l_part[part_idx] = 0.0f;
        }
        return;
    }

    const bool is_swa = (l.swa_layer_index != UINT32_MAX) && (d.swa_ring_pages > 0u);
    const std::uint32_t* table =
        d.table.block_tables + static_cast<std::size_t>(slot) * d.table.block_table_stride;
    const auto& bkv = is_swa ? d.swa_kv_bf16 : d.kv_bf16;
    const std::uint32_t max_pages = bkv.num_pages;

    __shared__ float k_lds[kPageTokens][kMuseMcuHeadDim];
    __shared__ float v_lds[kPageTokens][kMuseMcuHeadDim];

    const std::uint32_t d0 = lane * 4u;
    const bool is_global = (l.sliding_window == 0u);
    const float sm_scale_log2 =
        (is_global && d.global_attn_scale_mult != 1.0f)
            ? (d.sm_scale * d.global_attn_scale_mult * kLog2E)
            : (d.sm_scale * kLog2E);
    const float ach_bias_log2 =
        (is_global && d.ach_prompt_bias != 0.0f) ? (d.ach_prompt_bias * kLog2E) : 0.0f;
    float qv[4];
    load_q_row<false>(w, m, qh, d0, qv);

    float mc = -1e30f;
    float lc = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const std::uint32_t* qsa_pages_layer = use_qsa
        ? (d.qsa_sel_pages + static_cast<std::size_t>(l.global_layer_index) * kMuseMcuQsaMaxSelPages)
        : nullptr;
    for (std::uint32_t idx = split; idx < vis_pages_span; idx += splits) {
        const std::uint32_t lp = use_qsa ? qsa_pages_layer[idx] : (first_page + idx);
        const std::uint32_t phys = is_swa
            ? (slot * d.swa_ring_pages + (lp % d.swa_ring_pages))
            : ((lp < d.table.block_table_stride) ? static_cast<std::uint32_t>(table[lp]) : UINT32_MAX);
        if (phys >= max_pages) {
            if (t == 0u && d.error_word != nullptr) atomicOr(d.error_word, 1u);
            break;
        }
        const std::uint32_t page_base = lp * kPageTokens;
        load_bf16_page_to_lds(bkv, l.kv_layer_index, phys, page_base, rmin, max_vis_tokens, kvh, k_lds, v_lds);

        std::uint32_t tree_page_mask = 0xFFFFu;
        bool page_ok = true;
        if (has_tree && page_base + kPageTokens > cend) {
            tree_page_mask = 0u;
            if (page_base < cend) {
                const std::uint32_t cnt = cend - page_base;
                tree_page_mask = (cnt >= kPageTokens) ? 0xFFFFu : ((1u << cnt) - 1u);
            }
            for (std::uint32_t ai = anc_beg; ai < anc_end; ++ai) {
                const std::uint32_t ap = d.tree_anc_positions[ai] + g_off;
                if (ap >= page_base && ap < page_base + kPageTokens) {
                    tree_page_mask |= (1u << (ap - page_base));
                }
            }
            page_ok = (tree_page_mask != 0u);
        }
        if (page_ok) {
            for (std::uint32_t tok = 0u; tok < kPageTokens; ++tok) {
                const std::uint32_t pos = page_base + tok;
                if (pos < rmin) continue;
                if (has_tree) {
                    if ((tree_page_mask & (1u << tok)) == 0u) continue;
                } else {
                    if (pos >= max_vis_tokens) continue;
                }
                if (is_global && d.kv_mask_span_count != 0u && muse_kv_pos_masked(d, pos)) continue;
                const float4 k4 = *reinterpret_cast<const float4*>(&k_lds[tok][d0]);
                const float dot = device::wave32_sum(
                    qv[0] * k4.x + qv[1] * k4.y + qv[2] * k4.z + qv[3] * k4.w);
                float sc_log2 = dot * sm_scale_log2;
                if (ach_bias_log2 != 0.0f && pos < d.ach_prompt_end) {
                    sc_log2 += ach_bias_log2;
                }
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
        }
        __syncthreads();
    }

    if (lc > 0.0f) {
        *reinterpret_cast<float4*>(&w.attn_out_part[part_idx][d0]) = make_float4(o0, o1, o2, o3);
    }
    if (lane == 0u) {
        w.attn_m_part[part_idx] = mc;
        w.attn_l_part[part_idx] = lc;
    }
}

}

extern "C" {

__global__ __launch_bounds__(512)
void shelf_muse_mcu_pre_attn_norm_q4(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    const std::uint32_t lidx = na->layer_idx;
    if (m < d.rows) {
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        __shared__ alignas(16) bf16_t s_emb[kMuseMcuHidden];
        __shared__ float partial[16];
        if (lidx == 0u) {
            if (m == 0u && t < kMuseMcuMaxLayers) {
                w.kv_centroid_done[t] = 0u;
            }
            if (d.use_fused_embed != 0u && d.token_ids != nullptr) {
                const std::int32_t raw_tok = d.token_ids[m];
                const std::int64_t rel = static_cast<std::int64_t>(raw_tok) - static_cast<std::int64_t>(d.embed_vocab_offset);
                const bool tok_ok = (rel >= 0 && static_cast<std::uint64_t>(rel) < static_cast<std::uint64_t>(d.embed_vocab));
                if (!tok_ok) {
                    if (t == 0u && d.error_word != nullptr) atomicOr(d.error_word, 1u);
                    for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
                        *reinterpret_cast<uint2*>(s_emb + i4 * 4u) = make_uint2(0u, 0u);
                    }
                } else if (d.embed_bf16 != nullptr) {
                    const bf16_t* erow = d.embed_bf16 + static_cast<std::size_t>(rel) * kMuseMcuHidden;
                    for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
                        *reinterpret_cast<uint2*>(s_emb + i4 * 4u) = *reinterpret_cast<const uint2*>(erow + i4 * 4u);
                    }
                } else if (d.embed_i8_codes != nullptr && d.embed_i8_scales != nullptr) {
                    const std::int8_t* crow = d.embed_i8_codes + static_cast<std::size_t>(rel) * kMuseMcuHidden;
                    const std::uint16_t* srow = d.embed_i8_scales + static_cast<std::size_t>(rel) * (kMuseMcuHidden >> 5u);
                    for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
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
                for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
                    const std::uint32_t i = i4 * 4u;
                    const uint2 eraw = *reinterpret_cast<const uint2*>(s_emb + i);
                    const uint2 out2 = make_uint2(
                        static_cast<std::uint32_t>(to_bf16(bf16_bits_to_f32(static_cast<std::uint16_t>(eraw.x & 0xFFFFu)) * inv_emb).data) |
                            (static_cast<std::uint32_t>(to_bf16(bf16_bits_to_f32(static_cast<std::uint16_t>(eraw.x >> 16u)) * inv_emb).data) << 16u),
                        static_cast<std::uint32_t>(to_bf16(bf16_bits_to_f32(static_cast<std::uint16_t>(eraw.y & 0xFFFFu)) * inv_emb).data) |
                            (static_cast<std::uint32_t>(to_bf16(bf16_bits_to_f32(static_cast<std::uint16_t>(eraw.y >> 16u)) * inv_emb).data) << 16u));
                    *reinterpret_cast<uint2*>(w.hidden[m] + i) = out2;
                    *reinterpret_cast<uint2*>(s_emb + i) = out2;
                }
            } else {
                const bf16_t* src = d.input + static_cast<std::size_t>(m) * kMuseMcuHidden;
                for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
                    const std::uint32_t i = i4 * 4u;
                    const uint2 v = *reinterpret_cast<const uint2*>(src + i);
                    *reinterpret_cast<uint2*>(w.hidden[m] + i) = v;
                    *reinterpret_cast<uint2*>(s_emb + i) = v;
                }
            }
            __syncthreads();
        } else {
            for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
                const std::uint32_t i = i4 * 4u;
                *reinterpret_cast<uint2*>(s_emb + i) = *reinterpret_cast<const uint2*>(w.hidden[m] + i);
            }
            __syncthreads();
        }
        const MuseGlimmerLayerDesc& l = d.layers[lidx];
        const float inv = inverse_rms_hidden_cta<512u>(s_emb, d.rms_norm_eps, partial);
        constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;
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

__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(16)))
void shelf_muse_mcu_gemm5_qkv(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t q_tiles = d.local_query >> 4u;
    const std::uint32_t kv_tiles = d.local_kv >> 4u;
    const std::uint32_t blk_per_split = (q_tiles + kv_tiles + kv_tiles) >> 2u;
    const std::uint32_t split = blockIdx.x / blk_per_split;
    const std::uint32_t blk = blockIdx.x - split * blk_per_split;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt_g = blk * 4u + wave;

    std::uint32_t p_idx = kMuseQ;
    std::uint32_t nt = nt_g;
    std::uint32_t out_col = nt_g * 16u;
    if (nt_g >= q_tiles + kv_tiles) {
        p_idx = kMuseV;
        nt = nt_g - (q_tiles + kv_tiles);
        out_col = kMuseMcuQuery + kMuseMcuKv + nt * 16u;
    } else if (nt_g >= q_tiles) {
        p_idx = kMuseK;
        nt = nt_g - q_tiles;
        out_col = kMuseMcuQuery + nt * 16u;
    }
    constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;
    constexpr std::uint32_t kPerSplit = (kGroups + kMuseMcuQkvSplits - 1u) / kMuseMcuQkvSplits;
    const std::uint32_t kc0 = split * kPerSplit;
    const std::uint32_t kc1 = min(kGroups, kc0 + kPerSplit);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[p_idx]);
    const std::int8_t* codes = &w.codes[p_idx][0][0][0][0][0];
    const float* scales = &w.scales[p_idx][0][0];
    float* out = &w.accum_qkv[split][0][0];
    if (l.bits[p_idx] == 4u) {
        detail::exl3_wmma_wave_m16_packed<4u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuQkvTotal, out_col, d.rows, kMuseMcuHidden, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m16_packed<5u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuQkvTotal, out_col, d.rows, kMuseMcuHidden, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128)
void shelf_muse_mcu_gemm5_qkv_m32(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t q_tiles = d.local_query >> 4u;
    const std::uint32_t kv_tiles = d.local_kv >> 4u;
    const std::uint32_t blk_per_split = (q_tiles + kv_tiles + kv_tiles) >> 2u;
    const std::uint32_t split = blockIdx.x / blk_per_split;
    const std::uint32_t blk = blockIdx.x - split * blk_per_split;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt_g = blk * 4u + wave;

    std::uint32_t p_idx = kMuseQ;
    std::uint32_t nt = nt_g;
    std::uint32_t out_col = nt_g * 16u;
    if (nt_g >= q_tiles + kv_tiles) {
        p_idx = kMuseV;
        nt = nt_g - (q_tiles + kv_tiles);
        out_col = kMuseMcuQuery + kMuseMcuKv + nt * 16u;
    } else if (nt_g >= q_tiles) {
        p_idx = kMuseK;
        nt = nt_g - q_tiles;
        out_col = kMuseMcuQuery + nt * 16u;
    }
    constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;
    constexpr std::uint32_t kPerSplit = (kGroups + kMuseMcuQkvSplits - 1u) / kMuseMcuQkvSplits;
    const std::uint32_t kc0 = split * kPerSplit;
    const std::uint32_t kc1 = min(kGroups, kc0 + kPerSplit);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[p_idx]);
    const std::int8_t* codes = &w.codes[p_idx][0][0][0][0][0];
    const float* scales = &w.scales[p_idx][0][0];
    float* out = &w.accum_qkv[split][0][0];
    if (l.bits[p_idx] == 4u) {
        detail::exl3_wmma_wave_m32_packed<4u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuQkvTotal, out_col, d.rows, kMuseMcuHidden, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m32_packed<5u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuQkvTotal, out_col, d.rows, kMuseMcuHidden, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(16)))
void shelf_muse_mcu_gemm5_gate(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t blk_per_split = d.local_query >> 6u;
    const std::uint32_t split = blockIdx.x / blk_per_split;
    const std::uint32_t blk = blockIdx.x - split * blk_per_split;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt = blk * 4u + wave;
    constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;
    constexpr std::uint32_t kPerSplit = (kGroups + kMuseMcuGateSplits - 1u) / kMuseMcuGateSplits;
    const std::uint32_t kc0 = split * kPerSplit;
    const std::uint32_t kc1 = min(kGroups, kc0 + kPerSplit);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[kMuseAttnGate]);
    const std::int8_t* codes = &w.codes[kMuseAttnGate][0][0][0][0][0];
    const float* scales = &w.scales[kMuseAttnGate][0][0];
    float* out = &w.accum_gate[split][0][0];
    if (l.bits[kMuseAttnGate] == 4u) {
        detail::exl3_wmma_wave_m16_packed<4u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuQuery, nt * 16u, d.rows, kMuseMcuHidden, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m16_packed<5u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuQuery, nt * 16u, d.rows, kMuseMcuHidden, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128)
void shelf_muse_mcu_gemm5_gate_m32(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t blk_per_split = d.local_query >> 6u;
    const std::uint32_t split = blockIdx.x / blk_per_split;
    const std::uint32_t blk = blockIdx.x - split * blk_per_split;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt = blk * 4u + wave;
    constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;
    constexpr std::uint32_t kPerSplit = (kGroups + kMuseMcuGateSplits - 1u) / kMuseMcuGateSplits;
    const std::uint32_t kc0 = split * kPerSplit;
    const std::uint32_t kc1 = min(kGroups, kc0 + kPerSplit);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[kMuseAttnGate]);
    const std::int8_t* codes = &w.codes[kMuseAttnGate][0][0][0][0][0];
    const float* scales = &w.scales[kMuseAttnGate][0][0];
    float* out = &w.accum_gate[split][0][0];
    if (l.bits[kMuseAttnGate] == 4u) {
        detail::exl3_wmma_wave_m32_packed<4u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuQuery, nt * 16u, d.rows, kMuseMcuHidden, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m32_packed<5u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuQuery, nt * 16u, d.rows, kMuseMcuHidden, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_mcu_qkv_rot_append_k5(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    qkv_rot_append_impl<true, 5u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_mcu_qkv_rot_append_k4(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    qkv_rot_append_impl<true, 4u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_mcu_qkv_rot_append_bf16(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    qkv_rot_append_impl<false, 4u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128)
void shelf_muse_mcu_attn_split_k5(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    attn_split_rotg4_wmma_impl<5u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128)
void shelf_muse_mcu_attn_split_k4(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    attn_split_rotg4_wmma_impl<4u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_mcu_attn_verify_k5(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    attn_verify_rotg4_wmma_impl<5u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_mcu_attn_verify_k4(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    attn_verify_rotg4_wmma_impl<4u>(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_mcu_attn_split_bf16(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    attn_split_bf16_impl(na);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_mcu_attn_reduce_gate_q(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const std::uint32_t ctas_per_row = d.local_q_heads >> 3u;
    const std::uint32_t m = (ctas_per_row == 2u) ? (blockIdx.x >> 1u) : (blockIdx.x >> 2u);
    const std::uint32_t qblk = (ctas_per_row == 2u) ? (blockIdx.x & 1u) : (blockIdx.x & 3u);
    if (m < d.rows) {
        const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
        const std::uint32_t wave = threadIdx.x >> 5u;
        const std::uint32_t lane = threadIdx.x & 31u;
        const std::uint32_t qh = qblk * 8u + wave;
        const std::uint32_t d0 = lane * 4u;

        const std::uint32_t active_splits =
            (l.sliding_window != 0u) ? d.attn_splits_swa : d.attn_splits_global;
        const std::uint32_t part_base = (m * kMuseMcuQHeads + qh) * active_splits;
        float m_max = -1e30f;
        for (std::uint32_t s = 0u; s < active_splits; ++s) {
            m_max = fmaxf(m_max, w.attn_m_part[part_base + s]);
        }

        const std::uint32_t slot_m = static_cast<std::uint32_t>(d.slots[m]);
        const bool has_crystal_mass =
            (l.sliding_window == 0u) &&
            (slot_m == d.crystal_slot) &&
            (d.crystal_mass_bias > 0.0f) &&
            (d.crystal_mass_k != nullptr) &&
            (d.crystal_mass_v != nullptr) &&
            (l.global_layer_index != UINT32_MAX);
        float mass_sc_log2 = -1e30f;
        float mass_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (has_crystal_mass) {
            const std::uint32_t kvh = qh / kMuseMcuQPerKv;
            const std::size_t m_off =
                (static_cast<std::size_t>(l.global_layer_index) * d.local_kv_heads + kvh) *
                    kMuseMcuHeadDim +
                d0;
            const float4 mk = *reinterpret_cast<const float4*>(&d.crystal_mass_k[m_off]);
            const float4 mv = *reinterpret_cast<const float4*>(&d.crystal_mass_v[m_off]);
            float dot = 0.0f;
            if (d.kv_is_rotg4 != 0u) {
                const float4 qr = *reinterpret_cast<const float4*>(&w.q_rot[m][qh * kMuseMcuHeadDim + d0]);
                dot = qr.x * mk.x + qr.y * mk.y + qr.z * mk.z + qr.w * mk.w;
            } else {
                const bf16_t* qp = w.q_ready[m] + qh * kMuseMcuHeadDim + d0;
                dot = load_bf16(qp, 0u) * mk.x + load_bf16(qp, 1u) * mk.y +
                      load_bf16(qp, 2u) * mk.z + load_bf16(qp, 3u) * mk.w;
            }
            const float sum_dot = device::wave32_sum(dot);
            mass_sc_log2 = (sum_dot * d.sm_scale + d.crystal_mass_bias) * kLog2E;
            m_max = fmaxf(m_max, mass_sc_log2);
            mass_v[0] = mv.x;
            mass_v[1] = mv.y;
            mass_v[2] = mv.z;
            mass_v[3] = mv.w;
        }

        float sum_l = 0.0f;
        float out_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (std::uint32_t s = 0u; s < active_splits; ++s) {
            const float ms = w.attn_m_part[part_base + s];
            const float ls = w.attn_l_part[part_base + s];
            if (ls > 0.0f && ms > -1e29f) {
                const float sc = (ms == m_max) ? 1.0f : device::fast_exp2_f32(ms - m_max);
                sum_l += ls * sc;
                const float4 ov = *reinterpret_cast<const float4*>(&w.attn_out_part[part_base + s][d0]);
                out_v[0] += ov.x * sc;
                out_v[1] += ov.y * sc;
                out_v[2] += ov.z * sc;
                out_v[3] += ov.w * sc;
            }
        }
        if (has_crystal_mass && mass_sc_log2 > -1e29f) {
            const float sc_m = (mass_sc_log2 == m_max) ? 1.0f : device::fast_exp2_f32(mass_sc_log2 - m_max);
            sum_l += sc_m;
            out_v[0] += mass_v[0] * sc_m;
            out_v[1] += mass_v[1] * sc_m;
            out_v[2] += mass_v[2] * sc_m;
            out_v[3] += mass_v[3] * sc_m;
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

        const std::uint32_t gcol = qh * kMuseMcuHeadDim + d0;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        #pragma unroll
        for (std::uint32_t sp = 0u; sp < kMuseMcuGateSplits; ++sp) {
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

__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(16)))
void shelf_muse_mcu_gemm5_o(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t split = blockIdx.x / 104u;
    const std::uint32_t blk = blockIdx.x - split * 104u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt = blk * 4u + wave;
    const std::uint32_t groups = d.local_query >> 7u;
    const std::uint32_t k_per_split = (groups + kMuseMcuOSplits - 1u) / kMuseMcuOSplits;
    const std::uint32_t kc0 = split * k_per_split;
    const std::uint32_t kc1 = min(groups, kc0 + k_per_split);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[kMuseO]);
    const std::int8_t* codes = &w.codes[0][0][0][0][0][0];
    const float* scales = &w.scales[0][0][0];
    float* out = &w.accum_o[split][0][0];
    if (l.bits[kMuseO] == 4u) {
        detail::exl3_wmma_wave_m16_packed<4u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuHidden, nt * 16u, d.rows, d.local_query, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m16_packed<5u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuHidden, nt * 16u, d.rows, d.local_query, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128)
void shelf_muse_mcu_gemm5_o_m32(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t split = blockIdx.x / 104u;
    const std::uint32_t blk = blockIdx.x - split * 104u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt = blk * 4u + wave;
    const std::uint32_t groups = d.local_query >> 7u;
    const std::uint32_t k_per_split = (groups + kMuseMcuOSplits - 1u) / kMuseMcuOSplits;
    const std::uint32_t kc0 = split * k_per_split;
    const std::uint32_t kc1 = min(groups, kc0 + k_per_split);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[kMuseO]);
    const std::int8_t* codes = &w.codes[0][0][0][0][0][0];
    const float* scales = &w.scales[0][0][0];
    float* out = &w.accum_o[split][0][0];
    if (l.bits[kMuseO] == 4u) {
        detail::exl3_wmma_wave_m32_packed<4u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuHidden, nt * 16u, d.rows, d.local_query, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m32_packed<5u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuHidden, nt * 16u, d.rows, d.local_query, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(16)))
void shelf_muse_mcu_gemm4_mlp_gu(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t active_splits = (d.tp_size == 2u) ? 1u : kMuseMcuMlpGuSplits;
    const std::uint32_t blk_per_split = d.local_inter >> 5u;
    const std::uint32_t split = (active_splits == 1u) ? 0u : (blockIdx.x / blk_per_split);
    const std::uint32_t blk = blockIdx.x - split * blk_per_split;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt_g = blk * 4u + wave;
    const std::uint32_t half_tiles = d.local_inter >> 4u;
    const bool is_up = nt_g >= half_tiles;
    const std::uint32_t p_idx = is_up ? kMuseMlpUp : kMuseMlpGate;
    const std::uint32_t nt = is_up ? (nt_g - half_tiles) : nt_g;
    const std::uint32_t c_idx = is_up ? 1u : 0u;
    const std::uint32_t out_stride = d.local_inter * 2u;
    const std::uint32_t out_col = is_up ? (d.local_inter + nt * 16u) : (nt * 16u);
    constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;
    const std::uint32_t k_per_split = (kGroups + active_splits - 1u) / active_splits;
    const std::uint32_t kc0 = split * k_per_split;
    const std::uint32_t kc1 = min(kGroups, kc0 + k_per_split);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[p_idx]);
    const std::int8_t* codes = &w.codes[c_idx][0][0][0][0][0];
    const float* scales = &w.scales[c_idx][0][0];
    float* out = &w.accum_mlp_gu[split][0][0];
    if (l.bits[p_idx] == 4u) {
        detail::exl3_wmma_wave_m16_packed<4u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, out_stride, out_col, d.rows, kMuseMcuHidden, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m16_packed<5u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, out_stride, out_col, d.rows, kMuseMcuHidden, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128)
void shelf_muse_mcu_gemm4_mlp_gu_m32(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t active_splits = (d.tp_size == 2u) ? 1u : kMuseMcuMlpGuSplits;
    const std::uint32_t blk_per_split = d.local_inter >> 5u;
    const std::uint32_t split = (active_splits == 1u) ? 0u : (blockIdx.x / blk_per_split);
    const std::uint32_t blk = blockIdx.x - split * blk_per_split;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt_g = blk * 4u + wave;
    const std::uint32_t half_tiles = d.local_inter >> 4u;
    const bool is_up = nt_g >= half_tiles;
    const std::uint32_t p_idx = is_up ? kMuseMlpUp : kMuseMlpGate;
    const std::uint32_t nt = is_up ? (nt_g - half_tiles) : nt_g;
    const std::uint32_t c_idx = is_up ? 1u : 0u;
    const std::uint32_t out_stride = d.local_inter * 2u;
    const std::uint32_t out_col = is_up ? (d.local_inter + nt * 16u) : (nt * 16u);
    constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;
    const std::uint32_t k_per_split = (kGroups + active_splits - 1u) / active_splits;
    const std::uint32_t kc0 = split * k_per_split;
    const std::uint32_t kc1 = min(kGroups, kc0 + k_per_split);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[p_idx]);
    const std::int8_t* codes = &w.codes[c_idx][0][0][0][0][0];
    const float* scales = &w.scales[c_idx][0][0];
    float* out = &w.accum_mlp_gu[split][0][0];
    if (l.bits[p_idx] == 4u) {
        detail::exl3_wmma_wave_m32_packed<4u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, out_stride, out_col, d.rows, kMuseMcuHidden, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m32_packed<5u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, out_stride, out_col, d.rows, kMuseMcuHidden, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_mcu_swiglu_quant(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const std::uint32_t groups = d.local_inter >> 7u;
    const std::uint32_t ctas_per_row = (groups + 7u) >> 3u;
    const std::uint32_t m = blockIdx.x / ctas_per_row;
    const std::uint32_t blk = blockIdx.x - m * ctas_per_row;
    if (m < d.rows) {
        const std::uint32_t wave = threadIdx.x >> 5u;
        const std::uint32_t lane = threadIdx.x & 31u;
        const std::uint32_t g = blk * 8u + wave;
        if (g < groups) {
            const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
            const std::uint32_t col = g * 128u + lane * 4u;
            const std::uint32_t active_splits = (d.tp_size == 2u) ? 1u : kMuseMcuMlpGuSplits;
            const std::uint32_t out_stride = d.local_inter * 2u;
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            for (std::uint32_t sp = 0u; sp < active_splits; ++sp) {
                const float* row_ptr = &w.accum_mlp_gu[sp][0][0] + static_cast<std::size_t>(m) * out_stride;
                const float4 yg = *reinterpret_cast<const float4*>(row_ptr + col);
                const float4 yu = *reinterpret_cast<const float4*>(row_ptr + d.local_inter + col);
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

__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(16)))
void shelf_muse_mcu_gemm4_mlp_down(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t split = blockIdx.x / 104u;
    const std::uint32_t blk = blockIdx.x - split * 104u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt = blk * 4u + wave;
    const std::uint32_t groups = d.local_inter >> 7u;
    const std::uint32_t k_per_split = (groups + kMuseMcuMlpDownSplits - 1u) / kMuseMcuMlpDownSplits;
    const std::uint32_t kc0 = split * k_per_split;
    const std::uint32_t kc1 = min(groups, kc0 + k_per_split);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[kMuseMlpDown]);
    const std::int8_t* codes = &w.codes[0][0][0][0][0][0];
    const float* scales = &w.scales[0][0][0];
    float* out = &w.accum_mlp_down[split][0][0];
    if (l.bits[kMuseMlpDown] == 4u) {
        detail::exl3_wmma_wave_m16_packed<4u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuHidden, nt * 16u, d.rows, d.local_inter, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m16_packed<5u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuHidden, nt * 16u, d.rows, d.local_inter, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(128)
void shelf_muse_mcu_gemm4_mlp_down_m32(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
    const std::uint32_t split = blockIdx.x / 104u;
    const std::uint32_t blk = blockIdx.x - split * 104u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t nt = blk * 4u + wave;
    const std::uint32_t groups = d.local_inter >> 7u;
    const std::uint32_t k_per_split = (groups + kMuseMcuMlpDownSplits - 1u) / kMuseMcuMlpDownSplits;
    const std::uint32_t kc0 = split * k_per_split;
    const std::uint32_t kc1 = min(groups, kc0 + k_per_split);
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis[kMuseMlpDown]);
    const std::int8_t* codes = &w.codes[0][0][0][0][0][0];
    const float* scales = &w.scales[0][0][0];
    float* out = &w.accum_mlp_down[split][0][0];
    if (l.bits[kMuseMlpDown] == 4u) {
        detail::exl3_wmma_wave_m32_packed<4u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuHidden, nt * 16u, d.rows, d.local_inter, nt, kc0, kc1, lane);
    } else {
        detail::exl3_wmma_wave_m32_packed<5u, kMuseMcuMaxRows>(
            trellis, codes, scales, out, kMuseMcuHidden, nt * 16u, d.rows, d.local_inter, nt, kc0, kc1, lane);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_mcu_tail_lm_head6(const MuseMcuDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *dp;
    if (d.run_lm_head != 0u && d.output_rows > 0u) {
        MuseMcuWorkspace& w = *d.workspace;
        const std::uint32_t g = blockIdx.x;
        const std::uint32_t lm_groups = d.lm_head_rows >> 7u;
        if (g < lm_groups) {
            const std::uint32_t wave = threadIdx.x >> 5u;
            const std::uint32_t lane = threadIdx.x & 31u;
            const std::uint32_t nt = g * 8u + wave;
            const std::uint32_t rows = d.output_rows;
            constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;

            __shared__ float s_y[16u][128u];
            const auto* trellis = reinterpret_cast<const std::uint32_t*>(d.lm_trellis);
            const std::int8_t* codes = &w.codes[0][0][0][0][0][0];
            const float* scales = &w.scales[0][0][0];

            if (d.lm_bits == 6u) {
                detail::exl3_wmma_wave_m16_packed<6u, kMuseMcuMaxRows>(
                    trellis, codes, scales, &s_y[0][0], 128u, wave * 16u, rows, kMuseMcuHidden, nt, 0u, kGroups, lane);
            } else if (d.lm_bits == 5u) {
                detail::exl3_wmma_wave_m16_packed<5u, kMuseMcuMaxRows>(
                    trellis, codes, scales, &s_y[0][0], 128u, wave * 16u, rows, kMuseMcuHidden, nt, 0u, kGroups, lane);
            } else {
                detail::exl3_wmma_wave_m16_packed<4u, kMuseMcuMaxRows>(
                    trellis, codes, scales, &s_y[0][0], 128u, wave * 16u, rows, kMuseMcuHidden, nt, 0u, kGroups, lane);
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
                const std::uint32_t gcol = d.lm_vocab_offset + col_base;
                offer(l0, gcol + 0u);
                offer(l1, gcol + 1u);
                offer(l2, gcol + 2u);
                offer(l3, gcol + 3u);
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
void shelf_muse_mcu_tail_lm_head6_m32(const MuseMcuDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *dp;
    if (d.run_lm_head != 0u && d.output_rows > 0u) {
        MuseMcuWorkspace& w = *d.workspace;
        const std::uint32_t g = blockIdx.x;
        const std::uint32_t lm_groups = d.lm_head_rows >> 7u;
        if (g < lm_groups) {
            const std::uint32_t wave = threadIdx.x >> 5u;
            const std::uint32_t lane = threadIdx.x & 31u;
            const std::uint32_t nt = g * 8u + wave;
            const std::uint32_t rows = d.output_rows;
            constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;

            __shared__ float s_y[kMuseMcuMaxRows][128u];
            const auto* trellis = reinterpret_cast<const std::uint32_t*>(d.lm_trellis);
            const std::int8_t* codes = &w.codes[0][0][0][0][0][0];
            const float* scales = &w.scales[0][0][0];

            if (d.lm_bits == 6u) {
                detail::exl3_wmma_wave_m32_packed<6u, kMuseMcuMaxRows>(
                    trellis, codes, scales, &s_y[0][0], 128u, wave * 16u, rows, kMuseMcuHidden, nt, 0u, kGroups, lane);
            } else if (d.lm_bits == 5u) {
                detail::exl3_wmma_wave_m32_packed<5u, kMuseMcuMaxRows>(
                    trellis, codes, scales, &s_y[0][0], 128u, wave * 16u, rows, kMuseMcuHidden, nt, 0u, kGroups, lane);
            } else {
                detail::exl3_wmma_wave_m32_packed<4u, kMuseMcuMaxRows>(
                    trellis, codes, scales, &s_y[0][0], 128u, wave * 16u, rows, kMuseMcuHidden, nt, 0u, kGroups, lane);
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
                const std::uint32_t gcol = d.lm_vocab_offset + col_base;
                offer(l0, gcol + 0u);
                offer(l1, gcol + 1u);
                offer(l2, gcol + 2u);
                offer(l3, gcol + 3u);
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
void shelf_muse_mcu_tail_sample_rewind(const MuseMcuDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *dp;
    MuseMcuWorkspace& w = *d.workspace;
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t wave = t >> 5u;
    const std::uint32_t lane = t & 31u;

    __shared__ float s_margin[kMuseMcuMaxRows];
    __shared__ float s_top1_val;
    __shared__ float s_top2_val;
    __shared__ float s_approx_ent;
    __shared__ std::int32_t s_top1_id;
    if (t < kMuseMcuMaxRows) s_margin[t] = 100.0f;
    if (t == 0u) {
        s_top1_val = 0.0f;
        s_top2_val = 0.0f;
        s_approx_ent = 0.0f;
        s_top1_id = 0;
    }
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
                if (d.tp_size == 2u && d.lm_vocab_parallel != 0u && d.stochastic_enabled == 0u &&
                    d.tp_peer_inbox != nullptr && d.tp_my_inbox != nullptr) {
                    const std::uint32_t aslot = d.lm_argmax_slot & 1u;
                    const std::size_t aoff =
                        kMuseMcuTpArgmaxBaseOffset + static_cast<std::size_t>(aslot) * kMuseMcuTpArgmaxSlotBytes;
                    auto* peer_base = static_cast<std::uint8_t*>(d.tp_peer_inbox) + aoff;
                    auto* my_base = static_cast<std::uint8_t*>(d.tp_my_inbox) + aoff;
                    auto* peer_w = reinterpret_cast<uint4*>(peer_base);
                    auto* peer_m = reinterpret_cast<std::uint32_t*>(peer_base + kMuseMcuTpArgmaxPayloadBytes);
                    auto* my_w = reinterpret_cast<uint4*>(my_base);
                    auto* my_m = reinterpret_cast<std::uint32_t*>(my_base + kMuseMcuTpArgmaxPayloadBytes);
                    const uint4 local_pack = make_uint4(
                        __float_as_uint(b1),
                        static_cast<std::uint32_t>(bi1),
                        __float_as_uint(b2),
                        0u);
                    muse_p2p_ll_send(peer_w, peer_m, m, local_pack);
                    const uint4 peer_pack = muse_p2p_ll_recv(d.tp_aborted, d.error_word, my_w, my_m, m);
                    const float o1 = __uint_as_float(peer_pack.x);
                    const std::int32_t oi1 = static_cast<std::int32_t>(peer_pack.y);
                    const float o2 = __uint_as_float(peer_pack.z);
                    if (o1 > b1 || (o1 == b1 && oi1 < bi1)) {
                        b2 = fmaxf(b1, o2);
                        b1 = o1;
                        bi1 = oi1;
                    } else if (o1 > b2) {
                        b2 = o1;
                    }
                    muse_p2p_wait_stores();
                }
                if (d.stochastic_enabled == 0u && d.write_sampled != 0u && d.sampled_out != nullptr) {
                    d.sampled_out[m] = bi1;
                }
                s_margin[m] = (b2 > -1e29f) ? (b1 - b2) : 100.0f;
                if (m == 0u) {
                    s_top1_val = b1;
                    s_top2_val = (b2 > -1e29f) ? b2 : b1;
                    s_top1_id = (d.stochastic_enabled != 0u && d.sampled_out != nullptr) ? d.sampled_out[0] : bi1;
                }
            }
            if (m == 0u && d.tap_telemetry_enabled != 0u) {
                float z_part = 0.0f;
                float ez_part = 0.0f;
                for (std::uint32_t g = lane; g < lm_groups; g += 32u) {
                    const float vg = w.lm_top1_val[0][g];
                    const float diff = b1 - vg;
                    if (diff < 18.0f) {
                        const float p = expf(-diff);
                        z_part += p;
                        ez_part += p * diff;
                    }
                }
                const float z_sum = device::wave32_sum(z_part);
                const float ez_sum = device::wave32_sum(ez_part);
                if (lane == 0u) {
                    s_approx_ent = (z_sum > 1e-6f) ? (logf(z_sum) + ez_sum / z_sum) : 0.0f;
                }
            }
        }
    }
    __syncthreads();

    if (t == 0u) {
        auto* ctrl = d.ctrl;
        if (ctrl != nullptr) {
            ctrl->last_min_margin = (d.output_rows > 0u) ? s_margin[0] : 100.0f;
            ctrl->last_top1_val = s_top1_val;
            ctrl->last_top2_val = s_top2_val;
            ctrl->last_approx_entropy = s_approx_ent;
            ctrl->last_top1_id = s_top1_id;
            ctrl->last_rows = d.output_rows;
            ctrl->steps_executed += 1u;
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(512)
void shelf_muse_mcu_post_attn_res_pre_ff_norm_q2(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    if (m < d.rows) {
        const MuseGlimmerLayerDesc& l = d.layers[na->layer_idx];
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;

        __shared__ alignas(16) bf16_t s_norm[kMuseMcuHidden];
        __shared__ float partial[16];

        for (std::uint32_t g = wave; g < kGroups; g += 16u) {
            const std::uint32_t col = g * 128u + lane * 4u;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (std::uint32_t sp = 0u; sp < kMuseMcuOSplits; ++sp) {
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
        if (d.tp_size == 2u) {
            muse_tp2_allreduce_s_norm_cta(d, s_norm, m, na->layer_idx * 2u);
        }
        const float inv_post = inverse_rms_hidden_cta<512u>(s_norm, d.post_norm_eps, partial);

        for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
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
void shelf_muse_mcu_post_ff_tap_next_pre_attn(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    if (m < d.rows) {
        const std::uint32_t lidx = na->layer_idx;
        const MuseGlimmerLayerDesc& l = d.layers[lidx];
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;

        __shared__ alignas(16) bf16_t s_norm[kMuseMcuHidden];
        __shared__ float partial[16];

        for (std::uint32_t g = wave; g < kGroups; g += 16u) {
            const std::uint32_t col = g * 128u + lane * 4u;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (std::uint32_t sp = 0u; sp < kMuseMcuMlpDownSplits; ++sp) {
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
        if (d.tp_size == 2u) {
            muse_tp2_allreduce_s_norm_cta(d, s_norm, m, lidx * 2u + 1u);
        }
        const float inv_post = inverse_rms_hidden_cta<512u>(s_norm, d.post_norm_eps, partial);

        const std::uint32_t tp = na->tap_slot;
        bf16_t* tap_dst = (tp < d.tap_count && d.tap_outputs[tp] != nullptr)
                              ? (d.tap_outputs[tp] + static_cast<std::size_t>(m) * kMuseMcuHidden)
                              : nullptr;
        const bool is_last = (lidx + 1u >= d.layer_count);
        bf16_t* out_dst = (is_last && d.output_hidden != nullptr)
                              ? (d.output_hidden + static_cast<std::size_t>(m) * kMuseMcuHidden)
                              : nullptr;
        bf16_t* sel_dst = (is_last && d.run_lm_head != 0u && m < d.output_rows && d.selected_out != nullptr)
                              ? (d.selected_out + static_cast<std::size_t>(m) * kMuseMcuHidden)
                              : nullptr;

        for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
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
        if ((na->flags & kMuseMcuNodeFlagReadOnlyKv) != 0u &&
            d.loop_lora_a != nullptr && d.loop_lora_b != nullptr &&
            d.loop_lora_scale != 0.0f && d.loop_lora_rank > 0u &&
            d.loop_lora_slots >= 26u && na->aux_slot < d.loop_lora_slots) {
            const std::uint32_t lrank = min(d.loop_lora_rank, kMuseMcuMaxLoraRank);
            const std::size_t slot_elems = static_cast<std::size_t>(d.loop_lora_rank) * kMuseMcuHidden;
            const bf16_t* slot_a = d.loop_lora_a + static_cast<std::size_t>(na->aux_slot) * slot_elems;
            const bf16_t* slot_b = d.loop_lora_b + static_cast<std::size_t>(na->aux_slot) * slot_elems;
            __shared__ float s_lcoeff[kMuseMcuMaxLoraRank];
            for (std::uint32_t r = 0u; r < lrank; ++r) {
                const bf16_t* row_a = slot_a + static_cast<std::size_t>(r) * kMuseMcuHidden;
                float acc = 0.0f;
                for (std::uint32_t i = t; i < kMuseMcuHidden; i += 512u) {
                    acc += bf16_to_f32(s_norm[i]) * bf16_to_f32(row_a[i]);
                }
                const float ws = device::wave32_sum(acc);
                if (lane == 0u) partial[wave] = ws;
                __syncthreads();
                if (t == 0u) {
                    float tot = 0.0f;
                    #pragma unroll
                    for (std::uint32_t widx = 0u; widx < 16u; ++widx) tot += partial[widx];
                    s_lcoeff[r] = tot * d.loop_lora_scale;
                }
                __syncthreads();
            }
            for (std::uint32_t i = t; i < kMuseMcuHidden; i += 512u) {
                float v = bf16_to_f32(s_norm[i]);
                for (std::uint32_t r = 0u; r < lrank; ++r) {
                    const bf16_t* row_b = slot_b + static_cast<std::size_t>(r) * kMuseMcuHidden;
                    v += s_lcoeff[r] * bf16_to_f32(row_b[i]);
                }
                const bf16_t bv = to_bf16(v);
                s_norm[i] = bv;
                w.hidden[m][i] = bv;
            }
            __syncthreads();
        }
        if (((na->flags & kMuseMcuNodeFlagReadOnlyKv) == 0u || d.dstreamer_active != 0u) &&
            d.sleep_lora_a != nullptr && d.sleep_lora_b != nullptr &&
            d.sleep_lora_scale != 0.0f && d.sleep_lora_rank > 0u &&
            d.sleep_lora_slots >= 8u && d.layer_count >= 4u &&
            lidx + 4u >= d.layer_count) {
            const std::uint32_t sp = lidx - (d.layer_count - 4u);
            const std::uint32_t srank = min(d.sleep_lora_rank, kMuseMcuMaxLoraRank);
            const std::size_t slot_elems = static_cast<std::size_t>(d.sleep_lora_rank) * kMuseMcuHidden;
            const bf16_t* slot_gate = d.sleep_lora_a + static_cast<std::size_t>(sp * 2u) * slot_elems;
            const bf16_t* slot_up = d.sleep_lora_a + static_cast<std::size_t>(sp * 2u + 1u) * slot_elems;
            const bf16_t* slot_down = d.sleep_lora_b + static_cast<std::size_t>(sp * 2u) * slot_elems;
            __shared__ float s_scoeff[kMuseMcuMaxLoraRank];
            for (std::uint32_t r = 0u; r < srank; ++r) {
                const bf16_t* row_g = slot_gate + static_cast<std::size_t>(r) * kMuseMcuHidden;
                const bf16_t* row_u = slot_up + static_cast<std::size_t>(r) * kMuseMcuHidden;
                float acc_g = 0.0f;
                float acc_u = 0.0f;
                for (std::uint32_t i = t; i < kMuseMcuHidden; i += 512u) {
                    const float hv = bf16_to_f32(s_norm[i]);
                    acc_g += hv * bf16_to_f32(row_g[i]);
                    acc_u += hv * bf16_to_f32(row_u[i]);
                }
                const float wg = device::wave32_sum(acc_g);
                const float wu = device::wave32_sum(acc_u);
                if (lane == 0u) partial[wave] = wg;
                __syncthreads();
                float tg = 0.0f;
                if (t == 0u) {
                    #pragma unroll
                    for (std::uint32_t widx = 0u; widx < 16u; ++widx) tg += partial[widx];
                }
                __syncthreads();
                if (lane == 0u) partial[wave] = wu;
                __syncthreads();
                if (t == 0u) {
                    float tu = 0.0f;
                    #pragma unroll
                    for (std::uint32_t widx = 0u; widx < 16u; ++widx) tu += partial[widx];
                    const float silu_g = tg / (1.0f + __expf(-tg));
                    s_scoeff[r] = silu_g * tu * d.sleep_lora_scale;
                }
                __syncthreads();
            }
            for (std::uint32_t i = t; i < kMuseMcuHidden; i += 512u) {
                float v = bf16_to_f32(s_norm[i]);
                for (std::uint32_t r = 0u; r < srank; ++r) {
                    const bf16_t* row_d = slot_down + static_cast<std::size_t>(r) * kMuseMcuHidden;
                    v += s_scoeff[r] * bf16_to_f32(row_d[i]);
                }
                const bf16_t bv = to_bf16(v);
                s_norm[i] = bv;
                w.hidden[m][i] = bv;
                if (out_dst != nullptr) out_dst[i] = bv;
                if (sel_dst != nullptr) sel_dst[i] = bv;
            }
            __syncthreads();
        }
        if (d.dstreamer_anchor_hidden != nullptr && d.dstreamer_active == 0u &&
            (na->flags & kMuseMcuNodeFlagReadOnlyKv) == 0u &&
            lidx + 1u == d.layer_count) {
            const std::uint32_t slot = (d.slots != nullptr) ? d.slots[m] : 0u;
            const bool first_row_for_slot =
                (m == 0u) || (d.slots == nullptr) || (d.slots[m - 1u] != slot);
            if (slot < 64u && first_row_for_slot) {
                bf16_t* dst =
                    d.dstreamer_anchor_hidden + static_cast<std::size_t>(slot) * kMuseMcuHidden;
                for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
                    const std::uint32_t i = i4 * 4u;
                    *reinterpret_cast<uint2*>(dst + i) =
                        *reinterpret_cast<const uint2*>(s_norm + i);
                }
            }
        }
        if (d.tap_telemetry_enabled != 0u && d.ctrl != nullptr && m == 0u &&
            (lidx == 25u || lidx == 49u)) {
            constexpr std::uint32_t kBucket = kMuseMcuHidden / kMuseMcuTapProjDim;
            if (t < kMuseMcuTapProjDim) {
                float sum = 0.0f;
                float sq = 0.0f;
                const std::uint32_t base = t * kBucket;
                for (std::uint32_t j = 0u; j < kBucket; ++j) {
                    const float v = bf16_to_f32(s_norm[base + j]);
                    sum += v;
                    sq += v * v;
                }
                const float mean_v = sum * (1.0f / static_cast<float>(kBucket));
                if (lidx == 25u) {
                    d.ctrl->tap_proj_mid[t] = mean_v;
                } else {
                    d.ctrl->tap_proj_deep[t] = mean_v;
                }
                const float w_sq = device::wave32_sum(sq);
                if (lane == 0u) {
                    partial[wave] = w_sq;
                }
            }
            __syncthreads();
            if (t == 0u) {
                const float l2 = sqrtf(partial[0] + partial[1]);
                if (lidx == 25u) {
                    d.ctrl->tap_l2_mid = l2;
                } else {
                    d.ctrl->tap_l2_deep = l2;
                    float dot = 0.0f;
                    float na = 0.0f;
                    float nb = 0.0f;
                    for (std::uint32_t j = 0u; j < kMuseMcuTapProjDim; ++j) {
                        const float a = d.ctrl->tap_proj_mid[j];
                        const float b = d.ctrl->tap_proj_deep[j];
                        dot += a * b;
                        na += a * a;
                        nb += b * b;
                    }
                    const float den = sqrtf(na * nb);
                    d.ctrl->tap_cos_mid_deep = (den > 1e-7f) ? (dot / den) : 1.0f;
                }
            }
            __syncthreads();
        }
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
void shelf_muse_mcu_tail_hs_fwd(const MuseMcuDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *dp;
    if (d.run_lm_head != 0u && d.use_head_screen != 0u && d.output_rows > 0u) {
        MuseMcuWorkspace& w = *d.workspace;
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
            constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;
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

                    constexpr std::uint32_t kHsSubStride = 2u * kMuseMcuMaxRows * 8u;
                    const detail::int32x2_t aA =
                        a_ok ? *reinterpret_cast<const detail::int32x2_t*>(arow + static_cast<std::uint32_t>(q) * kHsSubStride)
                             : detail::int32x2_t{0, 0};
                    const detail::int32x2_t aB =
                        a_ok ? *reinterpret_cast<const detail::int32x2_t*>(arow + static_cast<std::uint32_t>(q + 4) * kHsSubStride)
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

            __shared__ float wmax[kMuseMcuMaxRows][8];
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
                        float mv = (d.lm_vocab_offset + j < d.vocab_size && raw_v == raw_v) ? raw_v : -FLT_MAX;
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
void shelf_muse_mcu_tail_hs_fwd_m32(const MuseMcuDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *dp;
    if (d.run_lm_head != 0u && d.use_head_screen != 0u && d.output_rows > 0u) {
        MuseMcuWorkspace& w = *d.workspace;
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
            constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;
            constexpr std::uint32_t kHsSubStride = 2u * kMuseMcuMaxRows * 8u;
            const std::uint32_t m_base0 = half * 8u;
            const std::uint32_t m_base1 = 16u + m_base0;
            const bool a_ok0 = col < rows;
            const bool a_ok1 = (16u + col) < rows;

            float out0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float out1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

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
                const std::int8_t* arow0 = a_ok0 ? (&w.codes[0][g][0][half][col][0]) : nullptr;
                const std::int8_t* arow1 = a_ok1 ? (&w.codes[0][g][0][half][16u + col][0]) : nullptr;

                detail::int32x8_t acc0{0, 0, 0, 0, 0, 0, 0, 0};
                detail::int32x8_t acc1{0, 0, 0, 0, 0, 0, 0, 0};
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

                    const detail::int32x2_t aA0 =
                        a_ok0 ? *reinterpret_cast<const detail::int32x2_t*>(arow0 + static_cast<std::uint32_t>(q) * kHsSubStride)
                              : detail::int32x2_t{0, 0};
                    const detail::int32x2_t aB0 =
                        a_ok0 ? *reinterpret_cast<const detail::int32x2_t*>(arow0 + static_cast<std::uint32_t>(q + 4) * kHsSubStride)
                              : detail::int32x2_t{0, 0};
                    acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aA0, true, bA, acc0, false);
                    acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aB0, true, bB, acc0, false);

                    const detail::int32x2_t aA1 =
                        a_ok1 ? *reinterpret_cast<const detail::int32x2_t*>(arow1 + static_cast<std::uint32_t>(q) * kHsSubStride)
                              : detail::int32x2_t{0, 0};
                    const detail::int32x2_t aB1 =
                        a_ok1 ? *reinterpret_cast<const detail::int32x2_t*>(arow1 + static_cast<std::uint32_t>(q + 4) * kHsSubStride)
                              : detail::int32x2_t{0, 0};
                    acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aA1, true, bA, acc1, false);
                    acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aB1, true, bB, acc1, false);
                }
                if (m_base0 < rows) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 8u; ++i) {
                        const std::uint32_t m = m_base0 + i;
                        if (m < rows) {
                            out0[i] += (sw * w.scales[0][g][m]) * (static_cast<float>(acc0[i]) - w.lm_gbias[g][m]);
                        }
                    }
                }
                if (m_base1 < rows) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 8u; ++i) {
                        const std::uint32_t m = m_base1 + i;
                        if (m < rows) {
                            out1[i] += (sw * w.scales[0][g][m]) * (static_cast<float>(acc1[i]) - w.lm_gbias[g][m]);
                        }
                    }
                }
                cw = nxt_cw;
                hi4 = nxt_hi4;
            }

            __shared__ float wmax[kMuseMcuMaxRows][8];
            const float cap = d.final_logit_softcapping;
            const float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
            auto finalize_tile = [&](std::uint32_t mb, const float (&oval)[8]) {
                if (mb < rows) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 8u; ++i) {
                        const std::uint32_t m = mb + i;
                        if (m < rows) {
                            const float raw_v = oval[i];
                            if (d.write_logits != 0u && d.logits_out != nullptr) {
                                float lv = raw_v * d.output_multiplier;
                                if (cap > 0.0f) lv = cap * tanhf(lv * inv_cap);
                                d.logits_out[static_cast<std::size_t>(m) * vocab + j] = lv;
                            }
                            float mv = (d.lm_vocab_offset + j < d.vocab_size && raw_v == raw_v) ? raw_v : -FLT_MAX;
                            #pragma unroll
                            for (int o = 8; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_xor(mv, o, 32));
                            if (col == 0u) wmax[m][wave] = mv;
                        }
                    }
                }
            };
            finalize_tile(m_base0, out0);
            finalize_tile(m_base1, out1);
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
void shelf_muse_mcu_tail_hs_pick(const MuseMcuDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *dp;
    if (d.run_lm_head != 0u && d.use_head_screen != 0u && d.output_rows > 0u) {
        MuseMcuWorkspace& w = *d.workspace;
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        const std::uint32_t nb = d.lm_head_rows >> 7u;
        const std::uint32_t rows = d.output_rows;
        const std::uint32_t hot = min(d.hs_hot, nb);

        __shared__ std::uint32_t s_seen[kMuseMcuLmMaxGroups];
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

        const std::uint32_t cap_u = min(d.hs_max_unique, kMuseMcuHsMaxUnique);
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
void shelf_muse_mcu_tail_hs_refine6(const MuseMcuDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *dp;
    if (d.run_lm_head != 0u && d.use_head_screen != 0u && d.output_rows > 0u) {
        MuseMcuWorkspace& w = *d.workspace;
        const std::uint32_t u = blockIdx.x;
        const std::uint32_t ucnt = min(w.hs_unique_count, d.hs_max_unique);
        if (u < ucnt) {
            const std::uint32_t g = w.hs_unique_blocks[u];
            const std::uint32_t wave = threadIdx.x >> 5u;
            const std::uint32_t lane = threadIdx.x & 31u;
            const std::uint32_t nt = g * 8u + wave;
            const std::uint32_t rows = d.output_rows;
            constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;

            __shared__ float s_y[16u][128u];
            const auto* trellis = reinterpret_cast<const std::uint32_t*>(d.lm_trellis);
            const std::int8_t* codes = &w.codes[0][0][0][0][0][0];
            const float* scales = &w.scales[0][0][0];

            detail::exl3_wmma_wave_m16_packed<6u, kMuseMcuMaxRows>(
                trellis, codes, scales, &s_y[0][0], 128u, wave * 16u, rows, kMuseMcuHidden, nt, 0u, kGroups, lane);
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
                const std::uint32_t gcol = d.lm_vocab_offset + col_base;
                offer(l0, gcol + 0u);
                offer(l1, gcol + 1u);
                offer(l2, gcol + 2u);
                offer(l3, gcol + 3u);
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
void shelf_muse_mcu_tail_hs_refine6_m32(const MuseMcuDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *dp;
    if (d.run_lm_head != 0u && d.use_head_screen != 0u && d.output_rows > 0u) {
        MuseMcuWorkspace& w = *d.workspace;
        const std::uint32_t u = blockIdx.x;
        const std::uint32_t ucnt = min(w.hs_unique_count, d.hs_max_unique);
        if (u < ucnt) {
            const std::uint32_t g = w.hs_unique_blocks[u];
            const std::uint32_t wave = threadIdx.x >> 5u;
            const std::uint32_t lane = threadIdx.x & 31u;
            const std::uint32_t nt = g * 8u + wave;
            const std::uint32_t rows = d.output_rows;
            constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;

            __shared__ float s_y[kMuseMcuMaxRows][128u];
            const auto* trellis = reinterpret_cast<const std::uint32_t*>(d.lm_trellis);
            const std::int8_t* codes = &w.codes[0][0][0][0][0][0];
            const float* scales = &w.scales[0][0][0];

            detail::exl3_wmma_wave_m32_packed<6u, kMuseMcuMaxRows>(
                trellis, codes, scales, &s_y[0][0], 128u, wave * 16u, rows, kMuseMcuHidden, nt, 0u, kGroups, lane);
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
                const std::uint32_t gcol = d.lm_vocab_offset + col_base;
                offer(l0, gcol + 0u);
                offer(l1, gcol + 1u);
                offer(l2, gcol + 2u);
                offer(l3, gcol + 3u);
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
void shelf_muse_mcu_tail_sample_stoch_hs(const MuseMcuDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *dp;
    const std::uint32_t m = blockIdx.x;
    if (d.run_lm_head != 0u && d.stochastic_enabled != 0u && d.use_head_screen != 0u &&
        m < d.output_rows && d.output_sampling_params != nullptr &&
        d.logits_out != nullptr && d.sampled_out != nullptr) {
        const MuseMcuWorkspace& w = *d.workspace;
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
void shelf_muse_mcu_tail_sample_stoch_full(const MuseMcuDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *dp;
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

__global__ __launch_bounds__(512)
void shelf_muse_mcu_loop_lora_prep(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    if (m < d.rows) {
        const std::uint32_t next_layer = na->aux_slot & 0xFFFFu;
        const std::uint32_t lora_slot = na->aux_slot >> 16u;
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;

        __shared__ alignas(16) bf16_t s_h[kMuseMcuHidden];
        __shared__ float partial[16];
        __shared__ float s_coeff[kMuseMcuMaxLoraRank];

        for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
            const std::uint32_t i = i4 * 4u;
            *reinterpret_cast<uint2*>(s_h + i) = *reinterpret_cast<const uint2*>(w.hidden[m] + i);
        }
        __syncthreads();

        const std::uint32_t rank = (d.loop_lora_a != nullptr && d.loop_lora_b != nullptr &&
                                    d.loop_lora_scale != 0.0f && d.loop_lora_slots < 26u &&
                                    lora_slot < d.loop_lora_slots)
                                       ? min(d.loop_lora_rank, kMuseMcuMaxLoraRank)
                                       : 0u;
        if (rank > 0u) {
            const std::size_t slot_off =
                static_cast<std::size_t>(lora_slot) * d.loop_lora_rank * kMuseMcuHidden;
            for (std::uint32_t r = 0u; r < rank; ++r) {
                const bf16_t* row_a = d.loop_lora_a + slot_off + static_cast<std::size_t>(r) * kMuseMcuHidden;
                float acc = 0.0f;
                for (std::uint32_t i = t; i < kMuseMcuHidden; i += 512u) {
                    acc += bf16_to_f32(s_h[i]) * bf16_to_f32(row_a[i]);
                }
                const float ws = device::wave32_sum(acc);
                if (lane == 0u) partial[wave] = ws;
                __syncthreads();
                if (t == 0u) {
                    float tot = 0.0f;
                    #pragma unroll
                    for (std::uint32_t widx = 0u; widx < 16u; ++widx) tot += partial[widx];
                    s_coeff[r] = tot * d.loop_lora_scale;
                }
                __syncthreads();
            }
            for (std::uint32_t i = t; i < kMuseMcuHidden; i += 512u) {
                float v = bf16_to_f32(s_h[i]);
                for (std::uint32_t r = 0u; r < rank; ++r) {
                    const bf16_t* row_b = d.loop_lora_b + slot_off + static_cast<std::size_t>(r) * kMuseMcuHidden;
                    v += s_coeff[r] * bf16_to_f32(row_b[i]);
                }
                const bf16_t bv = to_bf16(v);
                s_h[i] = bv;
                w.hidden[m][i] = bv;
            }
            __syncthreads();
        }

        if (next_layer < d.layer_count) {
            const float inv_next = inverse_rms_hidden_cta<512u>(s_h, d.rms_norm_eps, partial);
            const MuseGlimmerLayerDesc& nl = d.layers[next_layer];
            for (std::uint32_t g = wave; g < kGroups; g += 16u) {
                const std::uint32_t base = g * 128u + lane * 4u;
                const uint2 hraw = *reinterpret_cast<const uint2*>(s_h + base);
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
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(512)
void shelf_muse_mcu_sleep_lora_renorm(const MuseMcuDynamicArgs* dp) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *dp;
    MuseMcuWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    const std::uint32_t rank = (d.sleep_lora_a != nullptr && d.sleep_lora_b != nullptr &&
                                d.sleep_lora_scale != 0.0f)
                                   ? min(d.sleep_lora_rank, kMuseMcuMaxLoraRank)
                                   : 0u;
    if (m < d.rows && rank > 0u) {
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;

        __shared__ alignas(16) bf16_t s_h[kMuseMcuHidden];
        __shared__ float partial[16];
        __shared__ float s_coeff[kMuseMcuMaxLoraRank];

        for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
            const std::uint32_t i = i4 * 4u;
            *reinterpret_cast<uint2*>(s_h + i) = *reinterpret_cast<const uint2*>(w.hidden[m] + i);
        }
        __syncthreads();

        for (std::uint32_t r = 0u; r < rank; ++r) {
            const bf16_t* row_a = d.sleep_lora_a + static_cast<std::size_t>(r) * kMuseMcuHidden;
            float acc = 0.0f;
            for (std::uint32_t i = t; i < kMuseMcuHidden; i += 512u) {
                acc += bf16_to_f32(s_h[i]) * bf16_to_f32(row_a[i]);
            }
            const float ws = device::wave32_sum(acc);
            if (lane == 0u) partial[wave] = ws;
            __syncthreads();
            if (t == 0u) {
                float tot = 0.0f;
                #pragma unroll
                for (std::uint32_t widx = 0u; widx < 16u; ++widx) tot += partial[widx];
                s_coeff[r] = tot * d.sleep_lora_scale;
            }
            __syncthreads();
        }

        bf16_t* out_dst = (d.output_hidden != nullptr)
                              ? (d.output_hidden + static_cast<std::size_t>(m) * kMuseMcuHidden)
                              : nullptr;
        bf16_t* sel_dst = (d.run_lm_head != 0u && m < d.output_rows && d.selected_out != nullptr)
                              ? (d.selected_out + static_cast<std::size_t>(m) * kMuseMcuHidden)
                              : nullptr;

        for (std::uint32_t i = t; i < kMuseMcuHidden; i += 512u) {
            float v = bf16_to_f32(s_h[i]);
            for (std::uint32_t r = 0u; r < rank; ++r) {
                const bf16_t* row_b = d.sleep_lora_b + static_cast<std::size_t>(r) * kMuseMcuHidden;
                v += s_coeff[r] * bf16_to_f32(row_b[i]);
            }
            const bf16_t bv = to_bf16(v);
            s_h[i] = bv;
            w.hidden[m][i] = bv;
            if (out_dst != nullptr) out_dst[i] = bv;
            if (sel_dst != nullptr) sel_dst[i] = bv;
        }
        __syncthreads();

        if (d.run_lm_head != 0u && m < d.output_rows) {
            const float inv_next = inverse_rms_hidden_cta<512u>(s_h, d.rms_norm_eps, partial);
            for (std::uint32_t g = wave; g < kGroups; g += 16u) {
                const std::uint32_t base = g * 128u + lane * 4u;
                const uint2 hraw = *reinterpret_cast<const uint2*>(s_h + base);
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
void shelf_muse_mcu_qsa_proj(const MuseMcuLayerNodeArgs* ap) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuLayerNodeArgs a = *ap;
    const MuseMcuDynamicArgs& d = *a.dyn;
    const MuseGlimmerLayerDesc& l = d.layers[a.layer_idx];
    const std::uint32_t gl = l.global_layer_index;
    const std::uint32_t head_slot = blockIdx.x >> 4u;
    const std::uint32_t sub_cta = blockIdx.x & 15u;
    if (d.qsa_active != 0u && d.rows == 1u && gl < kMuseMcuQsaGlobalLayers &&
        head_slot < (kMuseMcuQsaQHeads + 1u) &&
        d.qsa_w_q != nullptr && d.qsa_w_k != nullptr &&
        d.qsa_w_q_scale != nullptr && d.qsa_w_k_scale != nullptr &&
        d.qsa_q_scratch != nullptr) {
        const MuseMcuWorkspace& w = *d.workspace;
        const std::uint32_t tid = threadIdx.x;
        const std::uint32_t wave = tid >> 5u;
        const std::uint32_t lane = tid & 31u;
        const std::uint32_t row = (sub_cta << 3u) + wave;
        __shared__ float s_wred[8];
        __shared__ float s_wmax[8];
        __shared__ alignas(16) bf16_t s_hnorm[kMuseMcuHidden];
        __shared__ alignas(16) std::int8_t s_hi8[kMuseMcuHidden];

        float ss = 0.0f;
        for (std::uint32_t k4 = tid; k4 < kMuseMcuHidden / 4u; k4 += 256u) {
            const uint2 h4 = *reinterpret_cast<const uint2*>(w.hidden[0] + k4 * 4u);
            const float x0 = bf16_bits_to_f32(static_cast<std::uint16_t>(h4.x & 0xFFFFu));
            const float x1 = bf16_bits_to_f32(static_cast<std::uint16_t>(h4.x >> 16u));
            const float x2 = bf16_bits_to_f32(static_cast<std::uint16_t>(h4.y & 0xFFFFu));
            const float x3 = bf16_bits_to_f32(static_cast<std::uint16_t>(h4.y >> 16u));
            ss += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        }
        const float wss = device::wave32_sum(ss);
        if (lane == 0u) s_wred[wave] = wss;
        __syncthreads();
        float tot_ss = 0.0f;
        #pragma unroll
        for (std::uint32_t wi = 0u; wi < 8u; ++wi) tot_ss += s_wred[wi];
        const float inv_rms = rsqrtf(tot_ss * (1.0f / static_cast<float>(kMuseMcuHidden)) + d.rms_norm_eps);

        float lmax = 0.0f;
        for (std::uint32_t k4 = tid; k4 < kMuseMcuHidden / 4u; k4 += 256u) {
            const std::uint32_t base = k4 * 4u;
            const uint2 h4 = *reinterpret_cast<const uint2*>(w.hidden[0] + base);
            const uint2 n4 = *reinterpret_cast<const uint2*>(l.input_layernorm + base);
            const float v0 = bf16_bits_to_f32(static_cast<std::uint16_t>(h4.x & 0xFFFFu)) * inv_rms *
                             (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(n4.x & 0xFFFFu)));
            const float v1 = bf16_bits_to_f32(static_cast<std::uint16_t>(h4.x >> 16u)) * inv_rms *
                             (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(n4.x >> 16u)));
            const float v2 = bf16_bits_to_f32(static_cast<std::uint16_t>(h4.y & 0xFFFFu)) * inv_rms *
                             (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(n4.y & 0xFFFFu)));
            const float v3 = bf16_bits_to_f32(static_cast<std::uint16_t>(h4.y >> 16u)) * inv_rms *
                             (1.0f + bf16_bits_to_f32(static_cast<std::uint16_t>(n4.y >> 16u)));
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            const uint2 out4 = make_uint2(
                static_cast<std::uint32_t>(to_bf16(v0).data) | (static_cast<std::uint32_t>(to_bf16(v1).data) << 16u),
                static_cast<std::uint32_t>(to_bf16(v2).data) | (static_cast<std::uint32_t>(to_bf16(v3).data) << 16u));
            *reinterpret_cast<uint2*>(s_hnorm + base) = out4;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
        if (lane == 0u) s_wmax[wave] = lmax;
        __syncthreads();
        float amax = 0.0f;
        #pragma unroll
        for (std::uint32_t wi = 0u; wi < 8u; ++wi) amax = fmaxf(amax, s_wmax[wi]);
        const float h_scale = fmaxf(amax / 127.0f, 1e-8f);
        const float inv_h_scale = 1.0f / h_scale;

        for (std::uint32_t k4 = tid; k4 < kMuseMcuHidden / 4u; k4 += 256u) {
            const std::uint32_t base = k4 * 4u;
            const uint2 h4 = *reinterpret_cast<const uint2*>(s_hnorm + base);
            auto qi = [&](std::uint16_t hb) -> std::uint8_t {
                const int qv = static_cast<int>(rintf(fmaxf(-127.0f, fminf(127.0f, bf16_bits_to_f32(hb) * inv_h_scale))));
                return static_cast<std::uint8_t>(static_cast<std::int8_t>(qv));
            };
            const std::uint32_t pk =
                static_cast<std::uint32_t>(qi(static_cast<std::uint16_t>(h4.x & 0xFFFFu))) |
                (static_cast<std::uint32_t>(qi(static_cast<std::uint16_t>(h4.x >> 16u))) << 8u) |
                (static_cast<std::uint32_t>(qi(static_cast<std::uint16_t>(h4.y & 0xFFFFu))) << 16u) |
                (static_cast<std::uint32_t>(qi(static_cast<std::uint16_t>(h4.y >> 16u))) << 24u);
            *reinterpret_cast<std::uint32_t*>(s_hi8 + base) = pk;
        }
        __syncthreads();

        const std::int8_t* w_row = nullptr;
        float w_scale = 1.0f;
        if (head_slot < kMuseMcuQsaQHeads) {
            const std::size_t q_row_idx =
                static_cast<std::size_t>(gl) * (kMuseMcuQsaQHeads * kMuseMcuQsaHeadDim) +
                static_cast<std::size_t>(head_slot) * kMuseMcuQsaHeadDim + row;
            w_row = d.qsa_w_q + q_row_idx * kMuseMcuHidden;
            w_scale = d.qsa_w_q_scale[q_row_idx];
        } else {
            const std::size_t k_row_idx =
                static_cast<std::size_t>(gl) * kMuseMcuQsaHeadDim + row;
            w_row = d.qsa_w_k + k_row_idx * kMuseMcuHidden;
            w_scale = d.qsa_w_k_scale[k_row_idx];
        }

        std::int32_t acc = 0;
        for (std::uint32_t k8 = lane; k8 < kMuseMcuHidden / 8u; k8 += 32u) {
            const std::uint32_t base = k8 * 8u;
            const uint2 h8 = *reinterpret_cast<const uint2*>(s_hi8 + base);
            const uint2 w8 = *reinterpret_cast<const uint2*>(w_row + base);
            acc = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h8.x), true, static_cast<std::int32_t>(w8.x), acc, false);
            acc = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h8.y), true, static_cast<std::int32_t>(w8.y), acc, false);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
        if (lane == 0u) {
            d.qsa_q_scratch[head_slot * kMuseMcuQsaHeadDim + row] =
                static_cast<float>(acc) * (h_scale * w_scale);
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_mcu_qsa_score(const MuseMcuLayerNodeArgs* ap) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuLayerNodeArgs a = *ap;
    const MuseMcuDynamicArgs& d = *a.dyn;
    const MuseGlimmerLayerDesc& l = d.layers[a.layer_idx];
    const std::uint32_t gl = l.global_layer_index;
    const std::uint32_t cta = blockIdx.x;
    if (d.qsa_active != 0u && gl < kMuseMcuQsaGlobalLayers && cta < kMuseMcuQsaScoreCtas &&
        d.qsa_fallback_flags != nullptr && d.qsa_score_scratch != nullptr) {
        const std::uint32_t warp = threadIdx.x >> 5u;
        const std::uint32_t lane = threadIdx.x & 31u;
        const std::uint32_t d0 = lane * 4u;
        if (cta == 0u && warp == 0u && d.rows == 1u && d.slots[0] < d.qsa_max_sequences &&
            d.qsa_k_partial != nullptr && d.qsa_k_cache_i8 != nullptr) {
            const std::uint32_t slot = d.slots[0];
            const std::uint32_t pos = d.positions[0] + d.global_pos_offset;
            float* part = d.qsa_k_partial +
                (static_cast<std::size_t>(slot) * kMuseMcuQsaGlobalLayers + gl) * kMuseMcuQsaHeadDim;
            const std::uint32_t sub = pos & 3u;
            const std::uint32_t blk = pos >> 2u;
            const bool commit = (sub == 3u) && (blk < d.qsa_max_blocks);
            float avg[4];
            float ss = 0.0f;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                const float raw_k = d.qsa_q_scratch[kMuseMcuQsaQHeads * kMuseMcuQsaHeadDim + d0 + e];
                const float acc = (sub == 0u) ? raw_k : (part[d0 + e] + raw_k);
                part[d0 + e] = acc;
                avg[e] = acc * 0.25f;
                ss += avg[e] * avg[e];
            }
            if (commit) {
                const float k_inv = rsqrtf(device::wave32_sum(ss) * (1.0f / 128.0f) + 1e-5f);
                float kn[4];
                float amax = 0.0f;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    kn[e] = avg[e] * k_inv * d.qsa_k_ln[gl * kMuseMcuQsaHeadDim + d0 + e];
                    amax = fmaxf(amax, fabsf(kn[e]));
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor(amax, off));
                }
                const float sc = fmaxf(amax / 127.0f, 1e-8f);
                const std::size_t base_blk =
                    (static_cast<std::size_t>(slot) * kMuseMcuQsaGlobalLayers + gl) * d.qsa_max_blocks + blk;
                if (lane == 0u) d.qsa_k_cache_scale[base_blk] = sc;
                std::int8_t* dst_k = d.qsa_k_cache_i8 + base_blk * kMuseMcuQsaHeadDim + d0;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    dst_k[e] = static_cast<std::int8_t>(static_cast<int>(
                        rintf(fmaxf(-127.0f, fminf(127.0f, kn[e] / sc)))));
                }
            }
        }

        const std::uint32_t pos = (d.rows == 1u) ? (d.positions[0] + d.global_pos_offset) : 0u;
        const std::uint32_t visible = pos + 1u;
        const std::uint32_t cur_blocks = min(visible >> 2u, d.qsa_max_blocks);
        const std::uint32_t far_end =
            (cur_blocks > d.qsa_local_blocks) ? (cur_blocks - d.qsa_local_blocks) : 0u;
        const std::uint32_t sink = d.qsa_sink_blocks;
        const bool skip_sparse =
            (d.rows != 1u) || (d.qsa_force_full_ga != 0u) ||
            (visible < d.qsa_min_sparse_tokens) ||
            (far_end <= sink + d.qsa_budget_blocks) ||
            (d.slots[0] >= d.qsa_max_sequences);
        if (skip_sparse) {
            if (cta == 0u && threadIdx.x == 0u) {
                d.qsa_fallback_flags[gl] = 1u;
                d.qsa_sel_page_counts[gl] = 0u;
            }
        } else {
            const std::uint32_t slot = d.slots[0];

            auto prep_q_pack = [&](std::uint32_t h_idx, float& out_sc) -> std::int32_t {
                float qv[4];
                float sq = 0.0f;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    qv[e] = d.qsa_q_scratch[h_idx * 128u + d0 + e];
                    sq += qv[e] * qv[e];
                }
                const float inv_r = rsqrtf(device::wave32_sum(sq) * (1.0f / 128.0f) + 1e-5f);
                float am = 0.0f;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    qv[e] *= inv_r * d.qsa_q_ln[gl * 128u + d0 + e];
                    am = fmaxf(am, fabsf(qv[e]));
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off));
                const float qsc = fmaxf(am / 127.0f, 1e-8f);
                const float inv_qsc = 1.0f / qsc;
                out_sc = qsc * 0.08838834764831845f;
                std::uint32_t pk = 0u;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    const int qi = static_cast<int>(rintf(fmaxf(-127.0f, fminf(127.0f, qv[e] * inv_qsc))));
                    pk |= (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(qi))) << (e * 8u));
                }
                return static_cast<std::int32_t>(pk);
            };
            float qsc0, qsc1, qsc2, qsc3;
            const std::int32_t qp0 = prep_q_pack(0u, qsc0);
            const std::int32_t qp1 = prep_q_pack(1u, qsc1);
            const std::int32_t qp2 = prep_q_pack(2u, qsc2);
            const std::int32_t qp3 = prep_q_pack(3u, qsc3);

            const float hs0 = d.qsa_head_scale[gl * 4u + 0u];
            const float hs1 = d.qsa_head_scale[gl * 4u + 1u];
            const float hs2 = d.qsa_head_scale[gl * 4u + 2u];
            const float hs3 = d.qsa_head_scale[gl * 4u + 3u];
            const float hb0 = d.qsa_head_bias[gl * 4u + 0u];
            const float hb1 = d.qsa_head_bias[gl * 4u + 1u];
            const float hb2 = d.qsa_head_bias[gl * 4u + 2u];
            const float hb3 = d.qsa_head_bias[gl * 4u + 3u];

            const std::size_t layer_blk_base =
                (static_cast<std::size_t>(slot) * kMuseMcuQsaGlobalLayers + gl) * d.qsa_max_blocks;
            const std::int8_t* k_base = d.qsa_k_cache_i8 + layer_blk_base * kMuseMcuQsaHeadDim;
            const float* sc_base = d.qsa_k_cache_scale + layer_blk_base;

            float w_sum = 0.0f;
            float w_max = 0.0f;
            for (std::uint32_t b = sink + cta * 8u + warp; b < far_end; b += kMuseMcuQsaScoreCtas * 8u) {
                const float ksc = sc_base[b];
                const std::int32_t kpack = *reinterpret_cast<const std::int32_t*>(
                    k_base + static_cast<std::size_t>(b) * kMuseMcuQsaHeadDim + d0);
                std::int32_t i0 = __builtin_amdgcn_sudot4(true, qp0, true, kpack, 0, false);
                std::int32_t i1 = __builtin_amdgcn_sudot4(true, qp1, true, kpack, 0, false);
                std::int32_t i2 = __builtin_amdgcn_sudot4(true, qp2, true, kpack, 0, false);
                std::int32_t i3 = __builtin_amdgcn_sudot4(true, qp3, true, kpack, 0, false);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    i0 += __shfl_xor(i0, off);
                    i1 += __shfl_xor(i1, off);
                    i2 += __shfl_xor(i2, off);
                    i3 += __shfl_xor(i3, off);
                }
                if (lane == 0u) {
                    const float sc =
                        fmaxf(static_cast<float>(i0) * (qsc0 * ksc) - hb0, 0.0f) * hs0 +
                        fmaxf(static_cast<float>(i1) * (qsc1 * ksc) - hb1, 0.0f) * hs1 +
                        fmaxf(static_cast<float>(i2) * (qsc2 * ksc) - hb2, 0.0f) * hs2 +
                        fmaxf(static_cast<float>(i3) * (qsc3 * ksc) - hb3, 0.0f) * hs3;
                    d.qsa_score_scratch[b] = sc;
                    w_sum += sc;
                    w_max = fmaxf(w_max, sc);
                }
            }
            __shared__ float s_wsum[8];
            __shared__ float s_wmax[8];
            if (lane == 0u) {
                s_wsum[warp] = w_sum;
                s_wmax[warp] = w_max;
            }
            __syncthreads();
            if (threadIdx.x == 0u) {
                float cs = 0.0f;
                float cm = 0.0f;
                #pragma unroll
                for (std::uint32_t widx = 0u; widx < 8u; ++widx) {
                    cs += s_wsum[widx];
                    cm = fmaxf(cm, s_wmax[widx]);
                }
                d.qsa_cta_sum_scratch[cta] = cs;
                d.qsa_cta_sum_scratch[kMuseMcuQsaScoreCtas + cta] = cm;
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(256)
void shelf_muse_mcu_qsa_select(const MuseMcuLayerNodeArgs* ap) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuLayerNodeArgs a = *ap;
    const MuseMcuDynamicArgs& d = *a.dyn;
    const MuseGlimmerLayerDesc& l = d.layers[a.layer_idx];
    const std::uint32_t gl = l.global_layer_index;
    if (d.qsa_active != 0u && gl < kMuseMcuQsaGlobalLayers && blockIdx.x == 0u &&
        d.qsa_fallback_flags != nullptr && d.qsa_sel_pages != nullptr) {
        const std::uint32_t pos = (d.rows == 1u) ? (d.positions[0] + d.global_pos_offset) : 0u;
        const std::uint32_t visible = pos + 1u;
        const std::uint32_t cur_blocks = min(visible >> 2u, d.qsa_max_blocks);
        const std::uint32_t far_end =
            (cur_blocks > d.qsa_local_blocks) ? (cur_blocks - d.qsa_local_blocks) : 0u;
        const std::uint32_t sink = d.qsa_sink_blocks;
        const std::uint32_t total_pages = (visible + 15u) >> 4u;
        const bool skip_sparse =
            (d.rows != 1u) || (d.qsa_force_full_ga != 0u) ||
            (visible < d.qsa_min_sparse_tokens) ||
            (far_end <= sink + d.qsa_budget_blocks) ||
            (d.slots[0] >= d.qsa_max_sequences) ||
            (total_pages > 131072u);
        if (!skip_sparse) {
            const std::uint32_t tid = threadIdx.x;
            __shared__ std::uint32_t s_hist[256];
            __shared__ float s_bsum[256];
            __shared__ std::uint32_t s_page_bm[4096];
            __shared__ float s_total_pos;
            __shared__ float s_max_sc;
            __shared__ float s_th_val;
            __shared__ std::uint32_t s_fallback;

            s_hist[tid] = 0u;
            s_bsum[tid] = 0.0f;
            for (std::uint32_t widx = tid; widx < 4096u; widx += 256u) {
                s_page_bm[widx] = 0u;
            }
            if (tid == 0u) {
                float tot = 0.0f;
                float mx = 0.0f;
                for (std::uint32_t c = 0u; c < kMuseMcuQsaScoreCtas; ++c) {
                    tot += d.qsa_cta_sum_scratch[c];
                    mx = fmaxf(mx, d.qsa_cta_sum_scratch[kMuseMcuQsaScoreCtas + c]);
                }
                s_total_pos = tot;
                s_max_sc = mx;
                s_fallback = (tot <= 1e-5f || mx <= 1e-6f) ? 1u : 0u;
            }
            __syncthreads();

            if (s_fallback == 0u) {
                const float inv_max = 255.0f / s_max_sc;
                constexpr float kInvTauLog2E = 2.8853900817779268f;
                std::uint32_t zero_cnt = 0u;
                for (std::uint32_t b = sink + tid; b < far_end; b += 256u) {
                    const float sc = d.qsa_score_scratch[b];
                    if (sc <= 0.0f) {
                        zero_cnt += 1u;
                    } else {
                        const std::uint32_t bin = min(255u, static_cast<std::uint32_t>(sc * inv_max));
                        const float w_prob = device::fast_exp2_f32((sc - s_max_sc) * kInvTauLog2E);
                        atomicAdd(&s_hist[bin], 1u);
                        atomicAdd(&s_bsum[bin], w_prob);
                    }
                }
                if (zero_cnt > 0u) {
                    atomicAdd(&s_hist[0], zero_cnt);
                }
                __syncthreads();

                if (tid == 0u) {
                    float total_prob = 0.0f;
                    for (std::uint32_t bi = 0u; bi < 256u; ++bi) total_prob += s_bsum[bi];
                    std::uint32_t acc_cnt = 0u;
                    float acc_sum = 0.0f;
                    std::uint32_t th_bin = 0u;
                    for (int bi = 255; bi >= 0; --bi) {
                        acc_cnt += s_hist[bi];
                        acc_sum += s_bsum[bi];
                        th_bin = static_cast<std::uint32_t>(bi);
                        if (acc_cnt >= d.qsa_budget_blocks) break;
                    }
                    const float mass_ratio = acc_sum / fmaxf(total_prob, 1e-8f);
                    float eff_th = d.qsa_fallback_mass_th;
                    if (eff_th > 0.0f && eff_th < 1.0f && d.qsa_budget_blocks > 0u) {
                        const float ratio =
                            static_cast<float>(far_end - sink) / static_cast<float>(d.qsa_budget_blocks);
                        if (ratio > 8.0f) {
                            const float noise_ratio =
                                ((1.0f - eff_th) / eff_th) * ((ratio - 1.0f) / 7.0f);
                            eff_th = 1.0f / (1.0f + noise_ratio);
                        }
                    }
                    if (mass_ratio < eff_th) {
                        s_fallback = 1u;
                    } else {
                        s_th_val = (static_cast<float>(th_bin) / 255.0f) * s_max_sc;
                    }
                }
                __syncthreads();

                if (s_fallback == 0u) {
                    const std::uint32_t sink_pages = (sink + 3u) >> 2u;
                    const std::uint32_t local_start_page = far_end >> 2u;
                    for (std::uint32_t pg = tid; pg < sink_pages && pg < total_pages; pg += 256u) {
                        atomicOr(&s_page_bm[pg >> 5u], 1u << (pg & 31u));
                    }
                    for (std::uint32_t pg = local_start_page + tid; pg < total_pages; pg += 256u) {
                        atomicOr(&s_page_bm[pg >> 5u], 1u << (pg & 31u));
                    }
                    const float th = s_th_val;
                    for (std::uint32_t b = sink + tid; b < far_end; b += 256u) {
                        if (d.qsa_score_scratch[b] >= th) {
                            const std::uint32_t pg = b >> 2u;
                            if (pg < total_pages) {
                                atomicOr(&s_page_bm[pg >> 5u], 1u << (pg & 31u));
                            }
                        }
                    }
                    __syncthreads();

                    if (tid == 0u) {
                        std::uint32_t* dst = d.qsa_sel_pages +
                            static_cast<std::size_t>(gl) * kMuseMcuQsaMaxSelPages;
                        const std::uint32_t bm_words = (total_pages + 31u) >> 5u;
                        std::uint32_t cnt = 0u;
                        bool overflow = false;
                        for (std::uint32_t wi = 0u; wi < bm_words; ++wi) {
                            std::uint32_t word = s_page_bm[wi];
                            while (word != 0u) {
                                const std::uint32_t bit = static_cast<std::uint32_t>(__ffs(word) - 1);
                                word &= (word - 1u);
                                const std::uint32_t pg = (wi << 5u) + bit;
                                if (pg < total_pages) {
                                    if (cnt < kMuseMcuQsaMaxSelPages) {
                                        dst[cnt++] = pg;
                                    } else {
                                        overflow = true;
                                        break;
                                    }
                                }
                            }
                            if (overflow) break;
                        }
                        if (overflow || cnt == 0u || cnt >= total_pages) {
                            s_fallback = 1u;
                        } else {
                            d.qsa_sel_page_counts[gl] = cnt;
                            d.qsa_fallback_flags[gl] = 0u;
                            if (d.qsa_stats != nullptr) {
                                atomicAdd(reinterpret_cast<unsigned long long*>(&d.qsa_stats[0]), 1ULL);
                                atomicAdd(reinterpret_cast<unsigned long long*>(&d.qsa_stats[1]), 1ULL);
                                atomicAdd(reinterpret_cast<unsigned long long*>(&d.qsa_stats[3]), static_cast<unsigned long long>(cnt));
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (tid == 0u && s_fallback != 0u) {
                d.qsa_fallback_flags[gl] = 1u;
                d.qsa_sel_page_counts[gl] = 0u;
                if (d.qsa_stats != nullptr) {
                    atomicAdd(reinterpret_cast<unsigned long long*>(&d.qsa_stats[0]), 1ULL);
                    atomicAdd(reinterpret_cast<unsigned long long*>(&d.qsa_stats[2]), 1ULL);
                }
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(512)
void shelf_muse_mcu_shallow_ple_inject(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    const std::uint32_t ple_dim = d.shallow_ple_dim;
    const std::uint32_t gate_dim = d.shallow_ple_gate_dim;
    if (m < d.rows && d.shallow_ple_e_conv != nullptr && d.shallow_ple_w_val != nullptr &&
        d.shallow_ple_alpha != 0.0f && ple_dim > 0u && ple_dim <= 2048u && gate_dim <= 128u) {
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;

        __shared__ alignas(16) bf16_t s_h[kMuseMcuHidden];
        __shared__ float s_e[2048];
        __shared__ float s_q[128];
        __shared__ float s_k[128];
        __shared__ float partial[16];
        __shared__ float s_rms_h;
        __shared__ float s_gate;
        __shared__ float s_eff;

        for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
            const std::uint32_t i = i4 * 4u;
            *reinterpret_cast<uint2*>(s_h + i) = *reinterpret_cast<const uint2*>(w.hidden[m] + i);
        }
        const bf16_t* e_row = d.shallow_ple_e_conv + static_cast<std::size_t>(m) * ple_dim;
        for (std::uint32_t j = t; j < ple_dim; j += 512u) {
            s_e[j] = bf16_to_f32(e_row[j]);
        }
        __syncthreads();

        float h_ss = 0.0f;
        for (std::uint32_t i = t; i < kMuseMcuHidden; i += 512u) {
            const float hv = bf16_to_f32(s_h[i]);
            h_ss += hv * hv;
        }
        const float wh = device::wave32_sum(h_ss);
        if (lane == 0u) partial[wave] = wh;
        __syncthreads();
        if (t == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (std::uint32_t wi = 0u; wi < 16u; ++wi) tot += partial[wi];
            s_rms_h = sqrtf(tot / static_cast<float>(kMuseMcuHidden) + 1e-6f);
        }
        __syncthreads();

        if (gate_dim > 0u && d.shallow_ple_w_q != nullptr && d.shallow_ple_w_key != nullptr) {
            const float inv_h = 1.0f / s_rms_h;
            if (t < gate_dim) {
                const bf16_t* qrow = d.shallow_ple_w_q + static_cast<std::size_t>(t) * kMuseMcuHidden;
                float qacc = 0.0f;
                for (std::uint32_t i = 0u; i < kMuseMcuHidden; ++i) {
                    qacc += (bf16_to_f32(s_h[i]) * inv_h) * bf16_to_f32(qrow[i]);
                }
                s_q[t] = qacc;
            }
            if (t >= 128u && t < 128u + gate_dim) {
                const std::uint32_t g = t - 128u;
                const bf16_t* krow = d.shallow_ple_w_key + static_cast<std::size_t>(g) * ple_dim;
                float kacc = 0.0f;
                for (std::uint32_t j = 0u; j < ple_dim; ++j) {
                    kacc += s_e[j] * bf16_to_f32(krow[j]);
                }
                s_k[g] = kacc;
            }
            __syncthreads();
            if (t == 0u) {
                float qn = 0.0f;
                float kn = 0.0f;
                float dot = 0.0f;
                for (std::uint32_t g = 0u; g < gate_dim; ++g) {
                    qn += s_q[g] * s_q[g];
                    kn += s_k[g] * s_k[g];
                    dot += s_q[g] * s_k[g];
                }
                const float cos_s = dot * rsqrtf(qn + 1e-8f) * rsqrtf(kn + 1e-8f);
                const float logit = fmaxf(-20.0f, fminf(20.0f, cos_s * d.shallow_ple_gate_scale + d.shallow_ple_gate_bias));
                s_gate = 1.0f / (1.0f + __expf(-logit));
            }
        } else if (t == 0u) {
            s_gate = 1.0f;
        }
        __syncthreads();

        float d_ss = 0.0f;
        for (std::uint32_t o = t; o < kMuseMcuHidden; o += 512u) {
            const bf16_t* wrow = d.shallow_ple_w_val + static_cast<std::size_t>(o) * ple_dim;
            float acc = 0.0f;
            for (std::uint32_t j = 0u; j < ple_dim; j += 4u) {
                const uint2 wr = *reinterpret_cast<const uint2*>(wrow + j);
                acc += bf16_bits_to_f32(static_cast<std::uint16_t>(wr.x & 0xFFFFu)) * s_e[j + 0u];
                acc += bf16_bits_to_f32(static_cast<std::uint16_t>(wr.x >> 16u)) * s_e[j + 1u];
                acc += bf16_bits_to_f32(static_cast<std::uint16_t>(wr.y & 0xFFFFu)) * s_e[j + 2u];
                acc += bf16_bits_to_f32(static_cast<std::uint16_t>(wr.y >> 16u)) * s_e[j + 3u];
            }
            d_ss += acc * acc;
        }
        const float wd = device::wave32_sum(d_ss);
        if (lane == 0u) partial[wave] = wd;
        __syncthreads();
        if (t == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (std::uint32_t wi = 0u; wi < 16u; ++wi) tot += partial[wi];
            const float rms_d = sqrtf(tot / static_cast<float>(kMuseMcuHidden) + 1e-6f);
            s_eff = d.shallow_ple_alpha * s_gate * (s_rms_h / fmaxf(rms_d, 1e-6f));
        }
        __syncthreads();

        const float eff = s_eff;
        for (std::uint32_t o = t; o < kMuseMcuHidden; o += 512u) {
            const bf16_t* wrow = d.shallow_ple_w_val + static_cast<std::size_t>(o) * ple_dim;
            float acc = 0.0f;
            for (std::uint32_t j = 0u; j < ple_dim; j += 4u) {
                const uint2 wr = *reinterpret_cast<const uint2*>(wrow + j);
                acc += bf16_bits_to_f32(static_cast<std::uint16_t>(wr.x & 0xFFFFu)) * s_e[j + 0u];
                acc += bf16_bits_to_f32(static_cast<std::uint16_t>(wr.x >> 16u)) * s_e[j + 1u];
                acc += bf16_bits_to_f32(static_cast<std::uint16_t>(wr.y & 0xFFFFu)) * s_e[j + 2u];
                acc += bf16_bits_to_f32(static_cast<std::uint16_t>(wr.y >> 16u)) * s_e[j + 3u];
            }
            const bf16_t bv = to_bf16(bf16_to_f32(s_h[o]) + eff * acc);
            s_h[o] = bv;
            w.hidden[m][o] = bv;
        }
        __syncthreads();

        const std::uint32_t next_layer = na->layer_idx + 1u;
        if (next_layer < d.layer_count) {
            const float inv_next = inverse_rms_hidden_cta<512u>(s_h, d.rms_norm_eps, partial);
            const MuseGlimmerLayerDesc& nl = d.layers[next_layer];
            for (std::uint32_t g = wave; g < kGroups; g += 16u) {
                const std::uint32_t base = g * 128u + lane * 4u;
                const uint2 hraw = *reinterpret_cast<const uint2*>(s_h + base);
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
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__global__ __launch_bounds__(512)
void shelf_muse_mcu_dstreamer_prep(const MuseMcuLayerNodeArgs* na) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const MuseMcuDynamicArgs& d = *na->dyn;
    MuseMcuWorkspace& w = *d.workspace;
    const std::uint32_t m = blockIdx.x;
    const std::uint32_t lidx = na->layer_idx;
    if (m < d.rows && lidx < d.layer_count) {
        const std::uint32_t t = threadIdx.x;
        const std::uint32_t wave = t >> 5u;
        const std::uint32_t lane = t & 31u;
        __shared__ alignas(16) bf16_t s_emb[kMuseMcuHidden];
        __shared__ float partial[16];
        __shared__ float s_cond[kMuseMcuMaxLoraRank];

        if (m == 0u && t < kMuseMcuMaxLayers) {
            w.kv_centroid_done[t] = 0u;
        }
        const std::int32_t raw_tok = (m == 0u && d.token_ids != nullptr)
            ? d.token_ids[0]
            : d.dstreamer_mask_token_id;
        const std::int64_t rel =
            static_cast<std::int64_t>(raw_tok) - static_cast<std::int64_t>(d.embed_vocab_offset);
        const bool tok_ok = (rel >= 0 && static_cast<std::uint64_t>(rel) < static_cast<std::uint64_t>(d.embed_vocab));
        if (!tok_ok) {
            for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
                *reinterpret_cast<uint2*>(s_emb + i4 * 4u) = make_uint2(0u, 0u);
            }
        } else if (d.embed_bf16 != nullptr) {
            const bf16_t* erow = d.embed_bf16 + static_cast<std::size_t>(rel) * kMuseMcuHidden;
            for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
                *reinterpret_cast<uint2*>(s_emb + i4 * 4u) = *reinterpret_cast<const uint2*>(erow + i4 * 4u);
            }
        } else if (d.embed_i8_codes != nullptr && d.embed_i8_scales != nullptr) {
            const std::int8_t* crow = d.embed_i8_codes + static_cast<std::size_t>(rel) * kMuseMcuHidden;
            const std::uint16_t* srow = d.embed_i8_scales + static_cast<std::size_t>(rel) * (kMuseMcuHidden >> 5u);
            for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
                const std::uint32_t i = i4 * 4u;
                const std::uint32_t cw = *reinterpret_cast<const std::uint32_t*>(crow + i);
                const float sc = f16_bits_to_f32(srow[i >> 5u]);
                const std::int8_t b0 = static_cast<std::int8_t>(cw & 0xFFu);
                const std::int8_t b1 = static_cast<std::int8_t>((cw >> 8u) & 0xFFu);
                const std::int8_t b2 = static_cast<std::int8_t>((cw >> 16u) & 0xFFu);
                const std::int8_t b3 = static_cast<std::int8_t>((cw >> 24u) & 0xFFu);
                *reinterpret_cast<uint2*>(s_emb + i) = make_uint2(
                    static_cast<std::uint32_t>(to_bf16(static_cast<float>(b0) * sc).data) |
                        (static_cast<std::uint32_t>(to_bf16(static_cast<float>(b1) * sc).data) << 16u),
                    static_cast<std::uint32_t>(to_bf16(static_cast<float>(b2) * sc).data) |
                        (static_cast<std::uint32_t>(to_bf16(static_cast<float>(b3) * sc).data) << 16u));
            }
        }
        __syncthreads();
        const float inv_emb = inverse_rms_hidden_cta<512u>(s_emb, d.rms_norm_eps, partial);
        for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
            const std::uint32_t i = i4 * 4u;
            const uint2 eraw = *reinterpret_cast<const uint2*>(s_emb + i);
            *reinterpret_cast<uint2*>(s_emb + i) = make_uint2(
                static_cast<std::uint32_t>(to_bf16(bf16_bits_to_f32(static_cast<std::uint16_t>(eraw.x & 0xFFFFu)) * inv_emb).data) |
                    (static_cast<std::uint32_t>(to_bf16(bf16_bits_to_f32(static_cast<std::uint16_t>(eraw.x >> 16u)) * inv_emb).data) << 16u),
                static_cast<std::uint32_t>(to_bf16(bf16_bits_to_f32(static_cast<std::uint16_t>(eraw.y & 0xFFFFu)) * inv_emb).data) |
                    (static_cast<std::uint32_t>(to_bf16(bf16_bits_to_f32(static_cast<std::uint16_t>(eraw.y >> 16u)) * inv_emb).data) << 16u));
        }
        __syncthreads();

        if (m >= 1u) {
            const std::uint32_t crank =
                (d.dstreamer_cond_a != nullptr && d.dstreamer_cond_b != nullptr &&
                 d.dstreamer_anchor_hidden != nullptr && d.dstreamer_cond_rank > 0u)
                    ? min(d.dstreamer_cond_rank, kMuseMcuMaxLoraRank)
                    : 0u;
            for (std::uint32_t r = 0u; r < crank; ++r) {
                const bf16_t* row_a = d.dstreamer_cond_a + static_cast<std::size_t>(r) * kMuseMcuHidden;
                float acc = 0.0f;
                for (std::uint32_t i = t; i < kMuseMcuHidden; i += 512u) {
                    acc += bf16_to_f32(d.dstreamer_anchor_hidden[i]) * bf16_to_f32(row_a[i]);
                }
                const float ws = device::wave32_sum(acc);
                if (lane == 0u) partial[wave] = ws;
                __syncthreads();
                if (t == 0u) {
                    float tot = 0.0f;
                    #pragma unroll
                    for (std::uint32_t wi = 0u; wi < 16u; ++wi) tot += partial[wi];
                    s_cond[r] = (tot / (1.0f + __expf(-tot))) * d.dstreamer_alpha;
                }
                __syncthreads();
            }
            const bf16_t* pe = (d.dstreamer_pos_emb != nullptr)
                ? (d.dstreamer_pos_emb + static_cast<std::size_t>(m - 1u) * kMuseMcuHidden)
                : nullptr;
            for (std::uint32_t i = t; i < kMuseMcuHidden; i += 512u) {
                float v = bf16_to_f32(s_emb[i]);
                if (pe != nullptr) v += bf16_to_f32(pe[i]);
                for (std::uint32_t r = 0u; r < crank; ++r) {
                    const bf16_t* row_b = d.dstreamer_cond_b + static_cast<std::size_t>(r) * kMuseMcuHidden;
                    v += s_cond[r] * bf16_to_f32(row_b[i]);
                }
                const bf16_t bv = to_bf16(v);
                s_emb[i] = bv;
                w.hidden[m][i] = bv;
            }
        } else {
            for (std::uint32_t i4 = t; i4 < kMuseMcuHidden / 4u; i4 += 512u) {
                const std::uint32_t i = i4 * 4u;
                *reinterpret_cast<uint2*>(w.hidden[0] + i) = *reinterpret_cast<const uint2*>(s_emb + i);
            }
        }
        __syncthreads();

        const MuseGlimmerLayerDesc& l = d.layers[lidx];
        const float inv = inverse_rms_hidden_cta<512u>(s_emb, d.rms_norm_eps, partial);
        constexpr std::uint32_t kGroups = kMuseMcuHidden / 128u;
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

}
}

#endif
