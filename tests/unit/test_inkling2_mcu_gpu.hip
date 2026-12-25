#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/exl3/rotate_out.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/models/inkling2/checkpoint.h>
#include <shelf/models/inkling2/decode_ops.h>
#include <shelf/models/inkling2/exl3_decode.h>
#include <shelf/models/inkling2/gpu_ops.h>
#include <shelf/models/inkling2/mcu_decode.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace shelf;
using namespace shelf::inkling2;

constexpr uint32_t kVocab = 256u;
constexpr uint32_t kUnpaddedVocab = 250u;
constexpr int32_t kWindow = 64;
constexpr int32_t kExtent = 64;
constexpr int32_t kCapacity = 96;
constexpr int32_t kSwaCapacity = 80;
constexpr float kNormEps = 1e-6f;
constexpr float kLogAlpha = 0.1f;
constexpr float kLogFloor = 16.0f;
constexpr float kQkClip = 22.0f;
constexpr float kRelClip = 8.0f;
constexpr float kGateSoftcap = 4.0f;
constexpr float kUpSoftcap = 25.0f;
constexpr float kLogitSoftcap = 30.0f;
constexpr float kRouteScale = 8.0f;

void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

void check_hip(hipError_t err, const char* op) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(err));
    }
}

void check_status(const Status& st, const char* op) {
    if (!st.ok()) {
        throw std::runtime_error(std::string(op) + ": " + st.message());
    }
}

__device__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

__device__ bf16_t f32_to_bf16_dev(float x) {
    const uint32_t bits = __float_as_uint(x);
    return bf16_t{static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u)};
}

__global__ void fill_u32_pattern(uint32_t* dst, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = hash_u32(static_cast<uint32_t>(i) ^ seed);
}

__global__ void fill_u16_const(uint16_t* dst, size_t n, uint16_t val) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void fill_bf16_pattern(bf16_t* dst, size_t n, uint32_t seed, float scale, float bias) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int32_t v = static_cast<int32_t>(hash_u32(static_cast<uint32_t>(i) ^ seed) % 17u) - 8;
        dst[i] = f32_to_bf16_dev(bias + static_cast<float>(v) * scale);
    }
}

__global__ void fill_f32_pattern(float* dst, size_t n, uint32_t seed, float scale, float bias) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int32_t v = static_cast<int32_t>(hash_u32(static_cast<uint32_t>(i) ^ seed) % 33u) - 16;
        dst[i] = bias + static_cast<float>(v) * scale;
    }
}

__global__ void fill_i8_pattern(int8_t* dst, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int32_t v = static_cast<int32_t>(hash_u32(static_cast<uint32_t>(i) ^ seed) % 255u) - 127;
        dst[i] = static_cast<int8_t>(v);
    }
}

__global__ void delayed_overwrite_embed_row(bf16_t* embed_bf16, uint32_t token, uint32_t spin_iters, uint32_t seed) {
    uint32_t acc = seed + threadIdx.x;
    for (uint32_t s = 0u; s < spin_iters; ++s) {
        acc = acc * 1664525u + 1013904223u;
    }
    const size_t base = static_cast<size_t>(token) * kInkling2McuHidden;
    for (uint32_t i = threadIdx.x; i < kInkling2McuHidden; i += blockDim.x) {
        const int32_t v = static_cast<int32_t>(hash_u32(i ^ seed ^ (acc & 0u)) % 17u) - 8;
        embed_bf16[base + i] = f32_to_bf16_dev(static_cast<float>(v) * 0.25f);
    }
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0u;

    void alloc(size_t n) {
        free_now();
        count = n;
        check_hip(hipMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), "hipMalloc");
    }

    void zero() {
        if (ptr && count) check_hip(hipMemset(ptr, 0, count * sizeof(T)), "hipMemset");
    }

    void free_now() noexcept {
        if (ptr != nullptr) {
            (void)hipFree(ptr);
            ptr = nullptr;
            count = 0u;
        }
    }

    ~DevBuf() noexcept { free_now(); }
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

struct StateBank {
    std::array<Inkling2McuStateDesc, kInkling2McuVisits> descs{};
    DevBuf<bf16_t> storage;
    DevBuf<uint16_t> rot_storage;

    void init(const std::array<Inkling2McuVisitDesc, kInkling2McuVisits>& visits, bool rotg4_full = false) {
        size_t total = 0u;
        size_t rot_total = 0u;
        for (uint32_t i = 0u; i < kInkling2McuVisits; ++i) {
            const int32_t cap = visits[i].sliding ? kSwaCapacity : kCapacity;
            if (!visits[i].sliding && rotg4_full) {
                const size_t slots = static_cast<size_t>(cap) * kInkling2McuKvHeads;
                rot_total += 2u * slots * (32u + 4u);
            } else {
                total += 2u * static_cast<size_t>(cap) * kInkling2McuKvWidth;
            }
            total += 2u * kInkling2McuHistoryRing * kInkling2McuKvWidth;
            total += 2u * kInkling2McuHistoryRing * kInkling2McuHidden;
        }
        storage.alloc(total);
        storage.zero();
        if (rot_total > 0u) {
            rot_storage.alloc(rot_total);
            rot_storage.zero();
        }
        bf16_t* cur = storage.ptr;
        uint16_t* rcur = rot_storage.ptr;
        for (uint32_t i = 0u; i < kInkling2McuVisits; ++i) {
            const int32_t cap = visits[i].sliding ? kSwaCapacity : kCapacity;
            auto& st = descs[i];
            st = {};
            st.capacity = cap;
            st.window = visits[i].sliding ? kWindow : 0;
            if (!visits[i].sliding && rotg4_full) {
                const size_t slots = static_cast<size_t>(cap) * kInkling2McuKvHeads;
                st.k_rot_codes = rcur; rcur += slots * 32u;
                st.k_rot_scales = rcur; rcur += slots * 4u;
                st.v_rot_codes = rcur; rcur += slots * 32u;
                st.v_rot_scales = rcur; rcur += slots * 4u;
            } else {
                st.key = cur; cur += static_cast<size_t>(cap) * kInkling2McuKvWidth;
                st.value = cur; cur += static_cast<size_t>(cap) * kInkling2McuKvWidth;
            }
            st.k_conv = cur; cur += kInkling2McuHistoryRing * kInkling2McuKvWidth;
            st.v_conv = cur; cur += kInkling2McuHistoryRing * kInkling2McuKvWidth;
            st.attn_conv = cur; cur += kInkling2McuHistoryRing * kInkling2McuHidden;
            st.mlp_conv = cur; cur += kInkling2McuHistoryRing * kInkling2McuHidden;
        }
    }

    void reset() {
        storage.zero();
        if (rot_storage.ptr != nullptr) rot_storage.zero();
    }
};

struct SyntheticModel {
    DevBuf<bf16_t> embed_bf16;
    DevBuf<int8_t> embed_codes;
    DevBuf<fp16_t> embed_scales;
    DevBuf<bf16_t> embed_norm;
    DevBuf<bf16_t> final_norm;
    DevBuf<float> output_query;
    DevBuf<uint32_t> unembed_trellis;
    DevBuf<uint16_t> unembed_suh;
    DevBuf<uint16_t> unembed_svh;

    DevBuf<float> attn_query;
    DevBuf<float> mlp_query;
    DevBuf<float> attn_message;
    DevBuf<float> kv_message;
    DevBuf<float> router_bias;
    DevBuf<bf16_t> attn_norm;
    DevBuf<bf16_t> mlp_norm;
    DevBuf<bf16_t> w_r;
    DevBuf<bf16_t> w_gate;
    DevBuf<int8_t> w_gate_codes;
    DevBuf<fp16_t> w_gate_scales;
    DevBuf<bf16_t> w_sink;
    DevBuf<bf16_t> q_scale;
    DevBuf<bf16_t> r_scale;
    DevBuf<bf16_t> relative;
    DevBuf<bf16_t> attn_conv;
    DevBuf<bf16_t> mlp_conv;
    DevBuf<bf16_t> k_conv_local;
    DevBuf<bf16_t> v_conv_local;
    DevBuf<bf16_t> k_conv_full;
    DevBuf<bf16_t> v_conv_full;
    DevBuf<bf16_t> k_taps;
    DevBuf<bf16_t> v_taps;
    DevBuf<bf16_t> router;

    DevBuf<bf16_t> ctrl_down;
    DevBuf<int8_t> ctrl_down_codes;
    DevBuf<fp16_t> ctrl_down_scales;
    DevBuf<bf16_t> ctrl_gain;
    DevBuf<int8_t> ctrl_gain_codes;
    DevBuf<fp16_t> ctrl_gain_scales;
    DevBuf<bf16_t> ctrl_forget;
    DevBuf<int8_t> ctrl_forget_codes;
    DevBuf<fp16_t> ctrl_forget_scales;

    DevBuf<uint32_t> q_trellis, k_trellis, v_trellis, o_trellis;
    DevBuf<uint16_t> q_suh, q_svh, k_suh, k_svh, v_suh, v_svh, o_suh, o_svh;

    DevBuf<uint32_t> exp_w13_trellis, exp_w2_trellis;
    DevBuf<uint16_t> exp_w13_suh, exp_w13_svh, exp_w2_suh, exp_w2_svh;

    DevBuf<float> logits_dev;

    std::array<Inkling2McuLayerDesc, kInkling2McuLayers> layers{};
    std::array<Inkling2McuVisitDesc, kInkling2McuVisits> visits{};

    void allocate_and_init() {
        auto launch_1d = [](size_t n) -> dim3 {
            return dim3(static_cast<uint32_t>((n + 255u) / 256u));
        };
        const uint16_t fp16_scale = __half_as_ushort(__float2half(0.0625f));
        const uint16_t fp16_i8_scale = __half_as_ushort(__float2half(1.0f / 2048.0f));
        const uint16_t fp16_ctrl_scale = __half_as_ushort(__float2half(1.0f / 8192.0f));

        embed_bf16.alloc(static_cast<size_t>(kVocab) * kInkling2McuHidden);
        embed_codes.alloc(static_cast<size_t>(kVocab) * kInkling2McuHidden);
        embed_scales.alloc(static_cast<size_t>(kVocab) * (kInkling2McuHidden / 32u));
        embed_norm.alloc(kInkling2McuHidden);
        final_norm.alloc(kInkling2McuHidden);
        output_query.alloc(kInkling2McuHidden);
        unembed_trellis.alloc(static_cast<size_t>(kVocab) * kInkling2McuHidden * 6u / 32u);
        unembed_suh.alloc(kInkling2McuHidden);
        unembed_svh.alloc(kVocab);

        attn_query.alloc(3u * kInkling2McuHidden);
        mlp_query.alloc(kInkling2McuHidden);
        attn_message.alloc(2u * kInkling2McuHidden);
        kv_message.alloc(2u * kInkling2McuHidden);
        router_bias.alloc(kInkling2McuExperts);
        attn_norm.alloc(3u * kInkling2McuHidden);
        mlp_norm.alloc(kInkling2McuHidden);
        w_r.alloc(static_cast<size_t>(kInkling2McuQHeads) * kInkling2McuDRel * kInkling2McuHidden);
        w_gate.alloc(static_cast<size_t>(kInkling2McuQWidth) * kInkling2McuHidden);
        w_gate_codes.alloc(static_cast<size_t>(kInkling2McuQWidth) * kInkling2McuHidden);
        w_gate_scales.alloc(static_cast<size_t>(kInkling2McuQWidth) * (kInkling2McuHidden / 32u));
        w_sink.alloc(static_cast<size_t>(kInkling2McuQHeads) * kInkling2McuHidden);
        q_scale.alloc(kInkling2McuQWidth);
        r_scale.alloc(kInkling2McuQHeads * kInkling2McuDRel);
        relative.alloc(kInkling2McuDRel * static_cast<size_t>(kExtent));
        attn_conv.alloc(kInkling2McuHidden * kInkling2McuTaps);
        mlp_conv.alloc(kInkling2McuHidden * kInkling2McuTaps);
        k_conv_local.alloc(kInkling2McuKvWidth * kInkling2McuTaps);
        v_conv_local.alloc(kInkling2McuKvWidth * kInkling2McuTaps);
        k_conv_full.alloc(kInkling2McuTaps * kInkling2McuKvWidth);
        v_conv_full.alloc(kInkling2McuTaps * kInkling2McuKvWidth);
        k_taps.alloc(kInkling2McuKvHeads * kInkling2McuTaps * kInkling2McuHidden);
        v_taps.alloc(kInkling2McuKvHeads * kInkling2McuTaps * kInkling2McuHidden);
        router.alloc(kInkling2McuExperts * kInkling2McuHidden);

        ctrl_down.alloc(static_cast<size_t>(kInkling2McuGateRank) * 2u * kInkling2McuHidden);
        ctrl_down_codes.alloc(static_cast<size_t>(kInkling2McuGateRank) * 2u * kInkling2McuHidden);
        ctrl_down_scales.alloc(static_cast<size_t>(kInkling2McuGateRank) * (2u * kInkling2McuHidden / 32u));
        ctrl_gain.alloc(static_cast<size_t>(kInkling2McuHidden) * kInkling2McuGateRank);
        ctrl_gain_codes.alloc(static_cast<size_t>(kInkling2McuHidden) * kInkling2McuGateRank);
        ctrl_gain_scales.alloc(static_cast<size_t>(kInkling2McuHidden) * (kInkling2McuGateRank / 32u));
        ctrl_forget.alloc(static_cast<size_t>(kInkling2McuHidden) * kInkling2McuGateRank);
        ctrl_forget_codes.alloc(static_cast<size_t>(kInkling2McuHidden) * kInkling2McuGateRank);
        ctrl_forget_scales.alloc(static_cast<size_t>(kInkling2McuHidden) * (kInkling2McuGateRank / 32u));

        q_trellis.alloc(static_cast<size_t>(kInkling2McuQWidth) * kInkling2McuHidden / 8u);
        k_trellis.alloc(static_cast<size_t>(kInkling2McuKvWidth) * kInkling2McuHidden / 8u);
        v_trellis.alloc(static_cast<size_t>(kInkling2McuKvWidth) * kInkling2McuHidden / 8u);
        o_trellis.alloc(static_cast<size_t>(kInkling2McuHidden) * kInkling2McuQWidth / 8u);
        q_suh.alloc(kInkling2McuHidden); q_svh.alloc(kInkling2McuQWidth);
        k_suh.alloc(kInkling2McuHidden); k_svh.alloc(kInkling2McuKvWidth);
        v_suh.alloc(kInkling2McuHidden); v_svh.alloc(kInkling2McuKvWidth);
        o_suh.alloc(kInkling2McuQWidth); o_svh.alloc(kInkling2McuHidden);

        const size_t w13_n = 2u * kInkling2McuInter;
        const size_t w13_k = kInkling2McuHidden;
        const size_t w2_n = kInkling2McuHidden;
        const size_t w2_k = kInkling2McuInter;
        exp_w13_trellis.alloc(static_cast<size_t>(kInkling2McuExperts) * (w13_k * w13_n / 8u));
        exp_w2_trellis.alloc(static_cast<size_t>(kInkling2McuExperts) * (w2_k * w2_n / 8u));
        exp_w13_suh.alloc(static_cast<size_t>(kInkling2McuExperts) * w13_k);
        exp_w13_svh.alloc(static_cast<size_t>(kInkling2McuExperts) * w13_n);
        exp_w2_suh.alloc(static_cast<size_t>(kInkling2McuExperts) * w2_k);
        exp_w2_svh.alloc(static_cast<size_t>(kInkling2McuExperts) * w2_n);

        logits_dev.alloc(kVocab);

        fill_bf16_pattern<<<launch_1d(embed_bf16.count), 256>>>(embed_bf16.ptr, embed_bf16.count, 101u, 0.0625f, 0.0f);
        fill_i8_pattern<<<launch_1d(embed_codes.count), 256>>>(embed_codes.ptr, embed_codes.count, 102u);
        fill_u16_const<<<launch_1d(embed_scales.count), 256>>>(
            reinterpret_cast<uint16_t*>(embed_scales.ptr), embed_scales.count, fp16_i8_scale);
        fill_bf16_pattern<<<launch_1d(embed_norm.count), 256>>>(embed_norm.ptr, embed_norm.count, 103u, 0.03125f, 1.0f);
        fill_bf16_pattern<<<launch_1d(final_norm.count), 256>>>(final_norm.ptr, final_norm.count, 104u, 0.03125f, 1.0f);
        fill_f32_pattern<<<launch_1d(output_query.count), 256>>>(output_query.ptr, output_query.count, 105u, 0.01f, 0.0f);
        fill_u32_pattern<<<launch_1d(unembed_trellis.count), 256>>>(unembed_trellis.ptr, unembed_trellis.count, 106u);
        fill_u16_const<<<launch_1d(unembed_suh.count), 256>>>(unembed_suh.ptr, unembed_suh.count, fp16_scale);
        fill_u16_const<<<launch_1d(unembed_svh.count), 256>>>(unembed_svh.ptr, unembed_svh.count, fp16_scale);

        fill_f32_pattern<<<launch_1d(attn_query.count), 256>>>(attn_query.ptr, attn_query.count, 201u, 0.01f, 0.0f);
        fill_f32_pattern<<<launch_1d(mlp_query.count), 256>>>(mlp_query.ptr, mlp_query.count, 202u, 0.01f, 0.0f);
        fill_f32_pattern<<<launch_1d(attn_message.count), 256>>>(attn_message.ptr, attn_message.count, 203u, 0.01f, 0.0f);
        fill_f32_pattern<<<launch_1d(kv_message.count), 256>>>(kv_message.ptr, kv_message.count, 204u, 0.01f, 0.0f);
        fill_f32_pattern<<<launch_1d(router_bias.count), 256>>>(router_bias.ptr, router_bias.count, 205u, 0.05f, 0.0f);
        fill_bf16_pattern<<<launch_1d(attn_norm.count), 256>>>(attn_norm.ptr, attn_norm.count, 206u, 0.03125f, 1.0f);
        fill_bf16_pattern<<<launch_1d(mlp_norm.count), 256>>>(mlp_norm.ptr, mlp_norm.count, 207u, 0.03125f, 1.0f);
        fill_bf16_pattern<<<launch_1d(w_r.count), 256>>>(w_r.ptr, w_r.count, 208u, 0.01f, 0.0f);
        fill_bf16_pattern<<<launch_1d(w_gate.count), 256>>>(w_gate.ptr, w_gate.count, 209u, 0.01f, 0.0f);
        fill_i8_pattern<<<launch_1d(w_gate_codes.count), 256>>>(w_gate_codes.ptr, w_gate_codes.count, 210u);
        fill_u16_const<<<launch_1d(w_gate_scales.count), 256>>>(
            reinterpret_cast<uint16_t*>(w_gate_scales.ptr), w_gate_scales.count, fp16_i8_scale);
        fill_bf16_pattern<<<launch_1d(w_sink.count), 256>>>(w_sink.ptr, w_sink.count, 211u, 0.01f, 0.0f);
        fill_bf16_pattern<<<launch_1d(q_scale.count), 256>>>(q_scale.ptr, q_scale.count, 212u, 0.03125f, 1.0f);
        fill_bf16_pattern<<<launch_1d(r_scale.count), 256>>>(r_scale.ptr, r_scale.count, 213u, 0.03125f, 1.0f);
        fill_bf16_pattern<<<launch_1d(relative.count), 256>>>(relative.ptr, relative.count, 214u, 0.05f, 0.0f);
        fill_bf16_pattern<<<launch_1d(attn_conv.count), 256>>>(attn_conv.ptr, attn_conv.count, 215u, 0.02f, 0.0f);
        fill_bf16_pattern<<<launch_1d(mlp_conv.count), 256>>>(mlp_conv.ptr, mlp_conv.count, 216u, 0.02f, 0.0f);
        fill_bf16_pattern<<<launch_1d(k_conv_local.count), 256>>>(k_conv_local.ptr, k_conv_local.count, 217u, 0.02f, 0.0f);
        fill_bf16_pattern<<<launch_1d(v_conv_local.count), 256>>>(v_conv_local.ptr, v_conv_local.count, 218u, 0.02f, 0.0f);
        fill_bf16_pattern<<<launch_1d(k_conv_full.count), 256>>>(k_conv_full.ptr, k_conv_full.count, 219u, 0.02f, 0.0f);
        fill_bf16_pattern<<<launch_1d(v_conv_full.count), 256>>>(v_conv_full.ptr, v_conv_full.count, 220u, 0.02f, 0.0f);
        fill_bf16_pattern<<<launch_1d(k_taps.count), 256>>>(k_taps.ptr, k_taps.count, 221u, 0.01f, 0.0f);
        fill_bf16_pattern<<<launch_1d(v_taps.count), 256>>>(v_taps.ptr, v_taps.count, 222u, 0.01f, 0.0f);
        fill_bf16_pattern<<<launch_1d(router.count), 256>>>(router.ptr, router.count, 223u, 0.01f, 0.0f);

        fill_bf16_pattern<<<launch_1d(ctrl_down.count), 256>>>(ctrl_down.ptr, ctrl_down.count, 301u, 0.004f, 0.0f);
        fill_i8_pattern<<<launch_1d(ctrl_down_codes.count), 256>>>(ctrl_down_codes.ptr, ctrl_down_codes.count, 302u);
        fill_u16_const<<<launch_1d(ctrl_down_scales.count), 256>>>(
            reinterpret_cast<uint16_t*>(ctrl_down_scales.ptr), ctrl_down_scales.count, fp16_ctrl_scale);
        fill_bf16_pattern<<<launch_1d(ctrl_gain.count), 256>>>(ctrl_gain.ptr, ctrl_gain.count, 303u, 0.004f, 0.0f);
        fill_i8_pattern<<<launch_1d(ctrl_gain_codes.count), 256>>>(ctrl_gain_codes.ptr, ctrl_gain_codes.count, 304u);
        fill_u16_const<<<launch_1d(ctrl_gain_scales.count), 256>>>(
            reinterpret_cast<uint16_t*>(ctrl_gain_scales.ptr), ctrl_gain_scales.count, fp16_ctrl_scale);
        fill_bf16_pattern<<<launch_1d(ctrl_forget.count), 256>>>(ctrl_forget.ptr, ctrl_forget.count, 305u, 0.004f, 0.0f);
        fill_i8_pattern<<<launch_1d(ctrl_forget_codes.count), 256>>>(ctrl_forget_codes.ptr, ctrl_forget_codes.count, 306u);
        fill_u16_const<<<launch_1d(ctrl_forget_scales.count), 256>>>(
            reinterpret_cast<uint16_t*>(ctrl_forget_scales.ptr), ctrl_forget_scales.count, fp16_ctrl_scale);

        fill_u32_pattern<<<launch_1d(q_trellis.count), 256>>>(q_trellis.ptr, q_trellis.count, 401u);
        fill_u32_pattern<<<launch_1d(k_trellis.count), 256>>>(k_trellis.ptr, k_trellis.count, 402u);
        fill_u32_pattern<<<launch_1d(v_trellis.count), 256>>>(v_trellis.ptr, v_trellis.count, 403u);
        fill_u32_pattern<<<launch_1d(o_trellis.count), 256>>>(o_trellis.ptr, o_trellis.count, 404u);
        fill_u16_const<<<launch_1d(q_suh.count), 256>>>(q_suh.ptr, q_suh.count, fp16_scale);
        fill_u16_const<<<launch_1d(q_svh.count), 256>>>(q_svh.ptr, q_svh.count, fp16_scale);
        fill_u16_const<<<launch_1d(k_suh.count), 256>>>(k_suh.ptr, k_suh.count, fp16_scale);
        fill_u16_const<<<launch_1d(k_svh.count), 256>>>(k_svh.ptr, k_svh.count, fp16_scale);
        fill_u16_const<<<launch_1d(v_suh.count), 256>>>(v_suh.ptr, v_suh.count, fp16_scale);
        fill_u16_const<<<launch_1d(v_svh.count), 256>>>(v_svh.ptr, v_svh.count, fp16_scale);
        fill_u16_const<<<launch_1d(o_suh.count), 256>>>(o_suh.ptr, o_suh.count, fp16_scale);
        fill_u16_const<<<launch_1d(o_svh.count), 256>>>(o_svh.ptr, o_svh.count, fp16_scale);

        fill_u32_pattern<<<launch_1d(exp_w13_trellis.count), 256>>>(exp_w13_trellis.ptr, exp_w13_trellis.count, 501u);
        fill_u32_pattern<<<launch_1d(exp_w2_trellis.count), 256>>>(exp_w2_trellis.ptr, exp_w2_trellis.count, 502u);
        fill_u16_const<<<launch_1d(exp_w13_suh.count), 256>>>(exp_w13_suh.ptr, exp_w13_suh.count, fp16_scale);
        fill_u16_const<<<launch_1d(exp_w13_svh.count), 256>>>(exp_w13_svh.ptr, exp_w13_svh.count, fp16_scale);
        fill_u16_const<<<launch_1d(exp_w2_suh.count), 256>>>(exp_w2_suh.ptr, exp_w2_suh.count, fp16_scale);
        fill_u16_const<<<launch_1d(exp_w2_svh.count), 256>>>(exp_w2_svh.ptr, exp_w2_svh.count, fp16_scale);
        check_hip(hipDeviceSynchronize(), "init model weights");
    }

    Inkling2McuInitDesc build_desc(StateBank& states, bool use_int8_w32, bool full_layer0, bool rotg4_full = false) {
        Config cfg{};
        for (size_t i = 0u; i < Config::layers; ++i) {
            cfg.local[i] = (i % 6u != 5u);
        }
        if (full_layer0) cfg.local[0] = false;
        const auto plan = shelf::inkling2::visits(cfg);
        for (size_t i = 0u; i < kInkling2McuVisits; ++i) {
            visits[i] = Inkling2McuVisitDesc{
                static_cast<uint32_t>(plan[i].physical),
                static_cast<uint32_t>(plan[i].pass),
                static_cast<uint32_t>(plan[i].cache_slot),
                static_cast<uint8_t>(plan[i].sliding ? 1u : 0u),
                static_cast<uint8_t>(plan[i].starts_block ? 1u : 0u),
                static_cast<uint8_t>(plan[i].restart ? 1u : 0u),
                0u,
            };
        }
        states.init(visits, rotg4_full);

        for (size_t i = 0u; i < kInkling2McuLayers; ++i) {
            auto& l = layers[i];
            l = {};
            const bool local = cfg.local[i];
            for (size_t s = 0u; s < 3u; ++s) {
                l.attn_query[s] = attn_query.ptr + (local ? 0u : s * kInkling2McuHidden);
                l.attn_norm[s] = attn_norm.ptr + (local ? 0u : s * kInkling2McuHidden);
            }
            l.mlp_query = mlp_query.ptr;
            l.attn_message = attn_message.ptr;
            l.kv_message = kv_message.ptr;
            l.router_bias = router_bias.ptr;
            l.mlp_norm = mlp_norm.ptr;
            l.r = w_r.ptr;
            if (use_int8_w32) {
                l.gate = nullptr;
                l.gate_codes = w_gate_codes.ptr;
                l.gate_scales = w_gate_scales.ptr;
            } else {
                l.gate = w_gate.ptr;
                l.gate_codes = nullptr;
                l.gate_scales = nullptr;
            }
            l.sink = w_sink.ptr;
            l.q_scale = q_scale.ptr;
            l.r_scale = r_scale.ptr;
            l.relative = relative.ptr;
            l.attn_conv = attn_conv.ptr;
            l.mlp_conv = mlp_conv.ptr;
            if (local) {
                l.k_conv = k_conv_local.ptr;
                l.v_conv = v_conv_local.ptr;
                l.k_taps = nullptr;
                l.v_taps = nullptr;
            } else {
                l.k_conv = k_conv_full.ptr;
                l.v_conv = v_conv_full.ptr;
                l.k_taps = k_taps.ptr;
                l.v_taps = v_taps.ptr;
            }
            l.router = router.ptr;
            for (size_t c = 0u; c < 4u; ++c) {
                auto& ctrl = l.controllers[c];
                ctrl = {};
                ctrl.norm = (c == 3u) ? l.mlp_norm : l.attn_norm[c];
                if (use_int8_w32) {
                    ctrl.down_codes = ctrl_down_codes.ptr;
                    ctrl.down_scales = ctrl_down_scales.ptr;
                    ctrl.gain_codes = ctrl_gain_codes.ptr;
                    ctrl.gain_scales = ctrl_gain_scales.ptr;
                    ctrl.forget_codes = ctrl_forget_codes.ptr;
                    ctrl.forget_scales = ctrl_forget_scales.ptr;
                } else {
                    ctrl.down = ctrl_down.ptr;
                    ctrl.gain = ctrl_gain.ptr;
                    ctrl.forget = ctrl_forget.ptr;
                }
            }
            l.proj_q = {q_trellis.ptr, q_suh.ptr, q_svh.ptr, kInkling2McuQWidth, kInkling2McuHidden};
            l.proj_k = {k_trellis.ptr, k_suh.ptr, k_svh.ptr, kInkling2McuKvWidth, kInkling2McuHidden};
            l.proj_v = {v_trellis.ptr, v_suh.ptr, v_svh.ptr, kInkling2McuKvWidth, kInkling2McuHidden};
            l.proj_o = {o_trellis.ptr, o_suh.ptr, o_svh.ptr, kInkling2McuHidden, kInkling2McuQWidth};
            l.exp_w13 = {
                exp_w13_trellis.ptr, exp_w13_suh.ptr, exp_w13_svh.ptr,
                static_cast<uint64_t>(kInkling2McuHidden) * (2u * kInkling2McuInter) / 8u,
                2u * kInkling2McuInter, kInkling2McuHidden,
            };
            l.exp_w2 = {
                exp_w2_trellis.ptr, exp_w2_suh.ptr, exp_w2_svh.ptr,
                static_cast<uint64_t>(kInkling2McuInter) * kInkling2McuHidden / 8u,
                kInkling2McuHidden, kInkling2McuInter,
            };
        }

        Inkling2McuInitDesc init{};
        init.device = 0;
        init.layers = layers.data();
        init.visits = visits.data();
        init.states = states.descs.data();
        if (use_int8_w32) {
            init.embed_codes = embed_codes.ptr;
            init.embed_scales = embed_scales.ptr;
        } else {
            init.embed_bf16 = embed_bf16.ptr;
        }
        init.embed_norm = embed_norm.ptr;
        init.final_norm = final_norm.ptr;
        init.output_query = output_query.ptr;
        init.unembed_trellis = unembed_trellis.ptr;
        init.unembed_suh = unembed_suh.ptr;
        init.unembed_svh = unembed_svh.ptr;
        init.vocab = kVocab;
        init.unpadded_vocab = kUnpaddedVocab;
        init.norm_eps = kNormEps;
        init.log_scaling_alpha = kLogAlpha;
        init.log_scaling_floor = kLogFloor;
        init.qk_clip = kQkClip;
        init.rel_clip = kRelClip;
        init.gate_softcap = kGateSoftcap;
        init.up_softcap = kUpSoftcap;
        init.logit_softcap = kLogitSoftcap;
        init.route_scale = kRouteScale;
        init.kernel_size = static_cast<int32_t>(kInkling2McuTaps);
        init.window = kWindow;
        init.extent = kExtent;
        init.normalize_values = true;
        init.logits_dev = logits_dev.ptr;
        return init;
    }
};

struct RefScratch {
    DevBuf<uint32_t> control;
    DevBuf<unsigned> counter;
    DevBuf<float> stack, prelude, bank, conv_out;
    DevBuf<float> decode_mixed, decode_message, decode_rank;
    DevBuf<bf16_t> decode_pair, attn, mlp, attended, active;
    DevBuf<float> q, k, v, r, gate, sink, k_taps, v_taps;
    DevBuf<float> attention_partial, router, routes, exl_partial;
    DevBuf<int> experts;
    DevBuf<int8_t> lm_codes;
    DevBuf<float> lm_scales, lm_accum, logits;

    void init() {
        constexpr size_t d = kInkling2McuHidden;
        control.alloc(2u);
        counter.alloc(1u); counter.zero();
        stack.alloc(kInkling2McuStackRows * d);
        prelude.alloc(d);
        bank.alloc(2u * d);
        conv_out.alloc(d);
        decode_mixed.alloc(3u * d);
        decode_message.alloc(3u * d);
        decode_rank.alloc(3u * kInkling2McuGateRank);
        decode_pair.alloc(6u * d);
        attn.alloc(3u * d);
        mlp.alloc(d);
        attended.alloc(kInkling2McuQWidth);
        active.alloc(kInkling2McuTopK * kInkling2McuInter);
        q.alloc(kInkling2McuQWidth);
        k.alloc(kInkling2McuKvWidth);
        v.alloc(kInkling2McuKvWidth);
        r.alloc(kInkling2McuQHeads * kInkling2McuDRel);
        gate.alloc(kInkling2McuQWidth);
        sink.alloc(kInkling2McuQHeads);
        k_taps.alloc(kInkling2McuKvHeads * kInkling2McuTaps);
        v_taps.alloc(kInkling2McuKvHeads * kInkling2McuTaps);
        attention_partial.alloc(kInkling2McuQHeads * kInkling2McuAttnSplits * (kInkling2McuHeadDim + 2u));
        router.alloc(kInkling2McuExperts);
        experts.alloc(kInkling2McuTopK);
        routes.alloc(kInkling2McuTopK);
        exl_partial.alloc(4u * 8u * 3072u);
        lm_codes.alloc(d);
        lm_scales.alloc(d / 128u);
        lm_accum.alloc(kVocab);
        logits.alloc(kVocab);
    }
};

std::vector<float> run_reference_decode(
    const Inkling2McuInitDesc& desc,
    RefScratch& w,
    uint32_t token,
    int pos) {
    namespace dec = decode_ops;
    hipStream_t s = nullptr;
    constexpr int d = dec::hidden;
    const std::array<uint32_t, 2> ctrl{token, static_cast<uint32_t>(pos)};
    check_hip(hipMemcpyAsync(w.control.ptr, ctrl.data(), sizeof(ctrl), hipMemcpyHostToDevice, s), "ref ctrl");
    const int* position = reinterpret_cast<const int*>(w.control.ptr + 1);
    auto row = [&](int i) { return w.stack.ptr + static_cast<size_t>(i) * d; };
    auto copy = [&](float* to, const float* from, size_t n) {
        check_hip(hipMemcpyAsync(to, from, n * sizeof(float), hipMemcpyDeviceToDevice, s), "ref copy");
    };
    auto exl_dense = [&](const bf16_t* x, const Inkling2McuExl3DenseDesc& m, float* out, float* partial, int splits) {
        return exl3_decode::Task{
            x, m.suh, m.svh, m.trellis, nullptr, 0u, 0u, 0u, partial, out,
            static_cast<int>(m.n), static_cast<int>(m.k), splits, 0.0f};
    };
    auto exl_exp = [&](const bf16_t* x, const Inkling2McuExl3ExpertDesc& m, const int* id, float* partial, int splits) {
        return exl3_decode::Task{
            x, m.suh, m.svh, m.trellis, id, m.trellis_stride_u32, m.k, m.n, partial, nullptr,
            static_cast<int>(m.n), static_cast<int>(m.k), splits, 0.0f};
    };

    if (desc.embed_codes != nullptr) {
        gpu_ops::embed_int8_w32(desc.embed_codes, desc.embed_scales, w.control.ptr, desc.embed_norm, row(0), d, desc.norm_eps, s, 1);
    } else {
        gpu_ops::embed(desc.embed_bf16, w.control.ptr, desc.embed_norm, row(0), d, desc.norm_eps, s, 1);
    }

    int block = 0;
    for (uint32_t vi = 0u; vi < kInkling2McuVisits; ++vi) {
        const auto& v = desc.visits[vi];
        const auto& l = desc.layers[v.physical];
        const auto& st = desc.states[v.cache_slot];
        constexpr int prelude_block = 1;
        if (v.restart) {
            copy(w.bank.ptr, row(prelude_block + 1), 2u * d);
            block = prelude_block;
            copy(row(block), w.prelude.ptr, d);
        } else if (v.physical == 6u) {
            copy(w.prelude.ptr, row(block), d);
        }
        auto stream_of = [&](int slot, int controller, const float* msg_q, const bf16_t* norm,
                             const float* query, bf16_t* out) {
            return dec::Stream{
                query, msg_q, v.pass ? nullptr : norm, out,
                w.decode_mixed.ptr + slot * d, w.decode_message.ptr + slot * d,
                w.decode_rank.ptr + slot * dec::gate_rank, w.decode_pair.ptr + 2 * slot * d,
                l.controllers[controller]};
        };
        auto mixing = [&](const dec::Streams& streams, const float* addend) {
            if (!v.pass) {
                dec::mix(w.stack.ptr, block + 1, d, addend, streams, desc.normalize_values, desc.norm_eps, s);
                return;
            }
            dec::mix_controlled(w.stack.ptr, block + 1, d, addend, w.bank.ptr, streams, desc.normalize_values, desc.norm_eps, s);
            dec::controller_rank(streams, s);
            dec::controller_blend(streams, desc.norm_eps, s);
        };
        const int count = (v.sliding && !v.pass) ? 1 : 3;
        dec::Streams attn{};
        attn.count = count;
        for (int j = 0; j < count; ++j) {
            attn.item[j] = stream_of(
                j, j, !v.pass ? nullptr : (j == 0 ? l.attn_message : l.kv_message + (j - 1) * d),
                l.attn_norm[j], l.attn_query[j], w.attn.ptr + j * d);
        }
        if (v.physical == 0u) {
            for (int j = 0; j < count; ++j) gpu_ops::rms(row(0), l.attn_norm[j], w.attn.ptr + j * d, d, desc.norm_eps, s, 1);
        } else {
            mixing(attn, nullptr);
        }
        const bf16_t* xq = w.attn.ptr;
        const bf16_t* xk = count == 3 ? w.attn.ptr + d : xq;
        const bf16_t* xv = count == 3 ? w.attn.ptr + 2 * d : xq;

        dec::Tasks tasks;
        tasks.add(l.r, xq, w.r.ptr, dec::q_heads * dec::d_rel, d, true);
        if (l.gate_codes) tasks.add_int8_w32(l.gate_codes, l.gate_scales, xq, w.gate.ptr, dec::q_width, d, true);
        else tasks.add(l.gate, xq, w.gate.ptr, dec::q_width, d, true);
        tasks.add(l.sink, xq, w.sink.ptr, dec::q_heads, d, true);
        if (!v.sliding) {
            tasks.add(l.k_taps, xk, w.k_taps.ptr, dec::kv_heads * dec::taps, d, true);
            tasks.add(l.v_taps, xv, w.v_taps.ptr, dec::kv_heads * dec::taps, d, true);
        }
        dec::project(tasks, s);

        exl3_decode::Tasks qkv;
        qkv.add(exl_dense(xq, l.proj_q, w.q.ptr, w.exl_partial.ptr, 3));
        qkv.add(exl_dense(xk, l.proj_k, w.k.ptr, w.exl_partial.ptr + 4 * dec::q_width, 3));
        qkv.add(exl_dense(xv, l.proj_v, w.v.ptr, w.exl_partial.ptr + 4 * (dec::q_width + dec::kv_width), 3));
        check_hip(exl3_decode::gemm(qkv, false, s), "ref qkv gemm");
        check_hip(exl3_decode::project(qkv, s), "ref qkv proj");

        const float alpha = v.sliding ? 0.0f : desc.log_scaling_alpha;
        dec::prepare({w.k.ptr, w.v.ptr, v.sliding ? nullptr : w.k_taps.ptr, v.sliding ? nullptr : w.v_taps.ptr,
                      w.q.ptr, w.r.ptr, l.k_conv, l.v_conv, l.q_scale, l.r_scale, st.k_conv, st.v_conv,
                      st.key, st.value, position, st.capacity, desc.kernel_size, desc.qk_clip, desc.rel_clip,
                      desc.norm_eps, alpha, desc.log_scaling_floor,
                      st.k_rot_codes, st.k_rot_scales, st.v_rot_codes, st.v_rot_scales}, s);
        dec::attend({w.q.ptr, w.r.ptr, w.gate.ptr, w.sink.ptr, l.relative, st.key, st.value,
                     w.attention_partial.ptr, w.attended.ptr, position, st.capacity, st.window,
                     v.sliding ? desc.window : desc.extent, dec::head_dim,
                     st.k_rot_codes, st.k_rot_scales, st.v_rot_codes, st.v_rot_scales}, s);
        float* attn_conv = v.starts_block ? row(++block) : w.conv_out.ptr;
        exl3_decode::Tasks o_tasks;
        o_tasks.add(exl_dense(w.attended.ptr, l.proj_o, attn_conv, w.exl_partial.ptr, 4));
        check_hip(exl3_decode::gemm(o_tasks, false, s), "ref o gemm");
        check_hip(exl3_decode::project_conv(o_tasks, {l.attn_conv, st.attn_conv, position, desc.kernel_size}, s), "ref o conv");

        dec::Streams mlp{};
        mlp.count = 1;
        mlp.item[0] = stream_of(0, 3, v.pass ? l.attn_message + d : nullptr, l.mlp_norm, l.mlp_query, w.mlp.ptr);
        mixing(mlp, v.starts_block ? nullptr : attn_conv);

        dec::route({l.router, w.mlp.ptr, l.router_bias, w.router.ptr, w.experts.ptr, w.routes.ptr, w.counter.ptr, desc.route_scale}, s);

        const dec::Conv tail_conv{l.mlp_conv, st.mlp_conv, position, desc.kernel_size};
        const float* residual = v.starts_block ? nullptr : row(block);
        exl3_decode::Tasks gate_up, down;
        for (int slot = 0; slot < dec::top_k; ++slot) {
            gate_up.add(exl_exp(w.mlp.ptr, l.exp_w13, w.experts.ptr + slot, w.exl_partial.ptr + slot * 4 * d, 2));
            down.add(exl_exp(w.active.ptr + slot * dec::intermediate, l.exp_w2, w.experts.ptr + slot, w.exl_partial.ptr + slot * 4 * d, 3));
        }
        check_hip(exl3_decode::gemm(gate_up, true, s), "ref w13 gemm");
        check_hip(exl3_decode::project_swiglu(gate_up, w.routes.ptr, w.active.ptr, desc.gate_softcap, desc.up_softcap, s), "ref swiglu");
        check_hip(exl3_decode::gemm(down, true, s), "ref w2 gemm");
        check_hip(exl3_decode::project_combine(down, {residual, attn_conv, row(block), tail_conv}, s), "ref combine");
    }

    dec::Streams head{};
    head.count = 1;
    head.item[0].query = desc.output_query;
    head.item[0].norm = desc.final_norm;
    head.item[0].out = w.mlp.ptr;
    dec::mix(w.stack.ptr, block + 1, d, nullptr, head, desc.normalize_values, desc.norm_eps, s);

    check_hip(kernel::launch_exl3_mul24_rotate_quantize(
        w.mlp.ptr, d, desc.unembed_suh, w.lm_codes.ptr, w.lm_scales.ptr, 1u, d, d, (d / 128u) * sizeof(float), s), "ref lm rq");
    check_hip(kernel::launch_exl3_mul24_gemm(
        w.lm_codes.ptr, w.lm_scales.ptr, d, (d / 128u) * sizeof(float),
        reinterpret_cast<const uint16_t*>(desc.unembed_trellis), 6u, w.lm_accum.ptr, 1u, kVocab, d, 1u, s), "ref lm gemm");
    check_hip(kernel::launch_exl3_mul24_rotate_out(
        w.lm_accum.ptr, desc.unembed_svh, w.logits.ptr, kernel::Exl3OutputDType::F32, 1u, kVocab, kVocab, 1u, s), "ref lm ro");
    gpu_ops::finish_linear(w.logits.ptr, static_cast<int>(kVocab), desc.logit_softcap, s);

    std::vector<float> out(kUnpaddedVocab);
    check_hip(hipMemcpyAsync(out.data(), w.logits.ptr, kUnpaddedVocab * sizeof(float), hipMemcpyDeviceToHost, s), "ref lm d2h");
    check_hip(hipStreamSynchronize(s), "ref sync");
    return out;
}

double compute_kl(const std::vector<float>& p, const std::vector<float>& q) {
    auto lse = [](const std::vector<float>& x) {
        const double mx = *std::max_element(x.begin(), x.end());
        double tot = 0.0;
        for (float v : x) tot += std::exp(static_cast<double>(v) - mx);
        return mx + std::log(tot);
    };
    const double pn = lse(p);
    const double qn = lse(q);
    double out = 0.0;
    for (size_t i = 0u; i < p.size(); ++i) {
        out += std::exp(static_cast<double>(p[i]) - pn) *
               ((static_cast<double>(p[i]) - pn) - (static_cast<double>(q[i]) - qn));
    }
    return out;
}

void assert_parity(const std::vector<float>& ref, const std::vector<float>& got, const char* label) {
    check(ref.size() == got.size() && !ref.empty(), label);
    double dot = 0.0, nr = 0.0, ng = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0u; i < ref.size(); ++i) {
        check(std::isfinite(ref[i]) && std::isfinite(got[i]), label);
        dot += static_cast<double>(ref[i]) * static_cast<double>(got[i]);
        nr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        ng += static_cast<double>(got[i]) * static_cast<double>(got[i]);
        max_abs = std::max(max_abs, std::fabs(ref[i] - got[i]));
    }
    const double cos = dot / std::sqrt(nr * ng);
    const double kl = compute_kl(ref, got);
    const double rms = std::sqrt(nr / static_cast<double>(ref.size()));
    const size_t top_r = static_cast<size_t>(std::max_element(ref.begin(), ref.end()) - ref.begin());
    const size_t top_g = static_cast<size_t>(std::max_element(got.begin(), got.end()) - got.begin());
    std::printf("[%s] rms=%.4f cos=%.8f KL=%.6g max_abs=%.6g top1=%zu/%zu\n",
                label, rms, cos, kl, max_abs, top_r, top_g);
    check(cos > 0.999 && kl >= -1e-12 && kl < 1e-3 && max_abs < 0.05f && top_r == top_g, label);
}

uint32_t argmax_vec(const std::vector<float>& v) {
    return static_cast<uint32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

struct EnvGuard {
    std::string key;
    bool had = false;
    std::string prev;

    explicit EnvGuard(const char* name) : key(name) {
        if (const char* v = std::getenv(name)) {
            had = true;
            prev = v;
        }
    }

    ~EnvGuard() {
        if (had) setenv(key.c_str(), prev.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        int count = 0;
        check_hip(hipGetDeviceCount(&count), "hipGetDeviceCount");
        if (count < 1) return 77;
        hipDeviceProp_t props{};
        check_hip(hipGetDeviceProperties(&props, 0), "hipGetDeviceProperties");
        if (!gpu::is_rdna4_arch_name(props.gcnArchName)) return 77;
        check_hip(gpu_ops::prepare(), "gpu_ops::prepare");

        SyntheticModel model;
        model.allocate_and_init();
        RefScratch ref_scratch;
        ref_scratch.init();

        {
            StateBank mcu_states, ref_states;
            auto mcu_desc = model.build_desc(mcu_states, false, false);
            auto ref_desc = model.build_desc(ref_states, false, false);
            auto rt_res = Inkling2McuDecodeRuntime::create(mcu_desc, nullptr);
            check_status(rt_res.status(), "create bf16 runtime");
            auto rt = rt_res.release();
            check(rt->valid() && rt->active_grid() > 0u, "runtime valid");

            {
                auto dup_res = Inkling2McuDecodeRuntime::create(mcu_desc, nullptr);
                check(!dup_res.ok(), "second concurrent runtime must be rejected");
            }

            std::vector<float> mcu_logits(kUnpaddedVocab);
            const std::array<uint32_t, 5> toks{1u, 17u, 42u, 128u, 249u};
            for (uint32_t pos = 0u; pos < toks.size(); ++pos) {
                auto ref_logits = run_reference_decode(ref_desc, ref_scratch, toks[pos], static_cast<int>(pos));
                check_status(rt->run_logits(toks[pos], pos, mcu_logits.data(), nullptr), "run_logits bf16");
                assert_parity(ref_logits, mcu_logits, "bf16_early");
            }

            for (uint32_t pos = 5u; pos <= 70u; ++pos) {
                const uint32_t tok = (pos * 13u + 7u) % kUnpaddedVocab;
                auto ref_logits = run_reference_decode(ref_desc, ref_scratch, tok, static_cast<int>(pos));
                check_status(rt->run_logits(tok, pos, mcu_logits.data(), nullptr), "run_logits long");
                if (pos == 35u || pos == 70u) {
                    assert_parity(ref_logits, mcu_logits, pos == 35u ? "multisplit_35" : "swa_wrap_70");
                }
            }

            mcu_states.reset();
            check_hip(hipMemset(model.logits_dev.ptr, 0x7f, kVocab * sizeof(float)), "poison logits_dev");
            std::vector<uint32_t> expected_seq32;
            expected_seq32.reserve(kInkling2McuMaxBurst);
            constexpr uint32_t kBurstTestSteps = 32u;
            uint32_t cur = 3u;
            for (uint32_t step = 0u; step < kBurstTestSteps; ++step) {
                check_status(rt->run_logits(cur, step, mcu_logits.data(), nullptr), "seq32 run_logits");
                cur = argmax_vec(mcu_logits);
                expected_seq32.push_back(cur);
            }

            mcu_states.reset();
            auto burst32_res = rt->run_greedy_burst(3u, 0u, kBurstTestSteps, std::nullopt, 96u, nullptr);
            check_status(burst32_res.status(), "run_greedy_burst 32");
            check(burst32_res.value() == expected_seq32, "full 32-step greedy burst matches run_logits sequence");

            mcu_states.reset();
            auto burst1_res = rt->run_greedy_burst(3u, 0u, 1u, std::nullopt, 96u, nullptr);
            check_status(burst1_res.status(), "run_greedy_burst 1");
            check(burst1_res.value().size() == 1u && burst1_res.value()[0] == expected_seq32[0],
                  "1-step burst matches");

            mcu_states.reset();
            auto first_eos_res = rt->run_greedy_burst(3u, 0u, 6u, expected_seq32[0], 96u, nullptr);
            check_status(first_eos_res.status(), "run_greedy_burst first-step eos");
            check(first_eos_res.value().size() == 1u && first_eos_res.value()[0] == expected_seq32[0],
                  "greedy burst stops on first-step EOS");

            mcu_states.reset();
            auto eos_res = rt->run_greedy_burst(3u, 0u, 6u, expected_seq32[1], 96u, nullptr);
            check_status(eos_res.status(), "run_greedy_burst eos");
            check(eos_res.value().size() == 2u &&
                  eos_res.value()[0] == expected_seq32[0] &&
                  eos_res.value()[1] == expected_seq32[1], "greedy burst stops at EOS");

            mcu_states.reset();
            auto last_eos_res = rt->run_greedy_burst(3u, 0u, 6u, expected_seq32[5], 96u, nullptr);
            check_status(last_eos_res.status(), "run_greedy_burst last-step eos");
            check(last_eos_res.value().size() == 6u && last_eos_res.value()[5] == expected_seq32[5],
                  "greedy burst stops at final-step EOS");

            mcu_states.reset();
            auto lim_res = rt->run_greedy_burst(3u, 10u, 8u, std::nullopt, 13u, nullptr);
            check_status(lim_res.status(), "run_greedy_burst pos_limit");
            check(lim_res.value().size() == 3u, "greedy burst stops at pos_limit");

            check(!rt->run_logits(kUnpaddedVocab, 0u, mcu_logits.data(), nullptr).ok(), "reject out-of-vocab run_logits");
            check(!rt->run_greedy_burst(kUnpaddedVocab, 0u, 2u, std::nullopt, 16u, nullptr).ok(), "reject out-of-vocab burst");
            check(!rt->run_greedy_burst(3u, 13u, 2u, std::nullopt, 13u, nullptr).ok(), "reject start_pos >= pos_limit");

            std::vector<uint16_t> saved_all_svh(kVocab);
            check_hip(hipMemcpy(saved_all_svh.data(), model.unembed_svh.ptr,
                                kVocab * sizeof(uint16_t), hipMemcpyDeviceToHost), "save all svh");

            const uint16_t fp16_nan = 0x7e00u;
            const uint16_t fp16_pos_inf = 0x7c00u;
            check_hip(hipMemcpy(model.unembed_svh.ptr + 7u, &fp16_nan, sizeof(uint16_t), hipMemcpyHostToDevice), "inject nan svh");
            mcu_states.reset();
            auto nan_res = rt->run_greedy_burst(3u, 0u, 2u, std::nullopt, 16u, nullptr);
            check(!nan_res.ok(), "greedy burst must reject NaN logits");

            check_hip(hipMemcpy(model.unembed_svh.ptr + 7u, &fp16_pos_inf, sizeof(uint16_t), hipMemcpyHostToDevice), "inject +inf svh");
            mcu_states.reset();
            auto inf_res = rt->run_greedy_burst(3u, 0u, 2u, std::nullopt, 16u, nullptr);
            check(!inf_res.ok(), "greedy burst must reject +Inf logits before softcap");

            check_hip(hipMemset(model.unembed_svh.ptr, 0, kVocab * sizeof(uint16_t)), "zero all svh");
            mcu_states.reset();
            auto tie_res = rt->run_greedy_burst(3u, 0u, 2u, std::nullopt, 16u, nullptr);
            check_status(tie_res.status(), "all-zero tie-break burst");
            check(tie_res.value().size() == 2u && tie_res.value()[0] == 0u && tie_res.value()[1] == 0u,
                  "all-zero tie-breaking selects smallest token id 0");

            check_hip(hipMemcpy(model.unembed_svh.ptr, saved_all_svh.data(),
                                kVocab * sizeof(uint16_t), hipMemcpyHostToDevice), "restore all svh");
            std::array<uint16_t, 6> pad_svh{fp16_nan, fp16_pos_inf, 0x7bffu, 0x7bffu, fp16_nan, 0x7bffu};
            check_hip(hipMemcpy(model.unembed_svh.ptr + kUnpaddedVocab, pad_svh.data(),
                                pad_svh.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "poison padding vocab svh");
            mcu_states.reset();
            auto pad_res = rt->run_greedy_burst(3u, 0u, 4u, std::nullopt, 16u, nullptr);
            check_status(pad_res.status(), "padding vocab ignored by argmax");
            check(pad_res.value().size() == 4u &&
                  std::equal(pad_res.value().begin(), pad_res.value().end(), expected_seq32.begin()),
                  "padding vocab poison does not affect unpadded argmax");
            check_hip(hipMemcpy(model.unembed_svh.ptr, saved_all_svh.data(),
                                kVocab * sizeof(uint16_t), hipMemcpyHostToDevice), "restore all svh after pad test");

            mcu_states.reset();
            delayed_overwrite_embed_row<<<1, 256, 0, nullptr>>>(model.embed_bf16.ptr, 5u, 40000u, 999u);
            std::vector<float> async_logits(kUnpaddedVocab);
            check_status(rt->run_logits(5u, 0u, async_logits.data(), nullptr), "run_logits after async default stream");
            mcu_states.reset();
            std::vector<float> sync_logits(kUnpaddedVocab);
            check_status(rt->run_logits(5u, 0u, sync_logits.data(), nullptr), "run_logits after sync");
            check(async_logits == sync_logits, "default stream wait_stream synchronizes prior kernel");

            for (uint32_t cycle = 0u; cycle < 5u; ++cycle) {
                check_status(rt->pause(), "pause cycle");
                mcu_states.reset();
                std::vector<float> resumed_logits(kUnpaddedVocab);
                check_status(rt->run_logits(5u, 0u, resumed_logits.data(), nullptr), "run_logits after pause cycle");
                check(resumed_logits == sync_logits, "resumed logits match across pause cycles");
                mcu_states.reset();
                auto resumed_burst = rt->run_greedy_burst(3u, 0u, 4u, std::nullopt, 16u, nullptr);
                check_status(resumed_burst.status(), "burst after pause cycle");
                check(std::equal(resumed_burst.value().begin(), resumed_burst.value().end(), expected_seq32.begin()),
                      "resumed burst matches across pause cycles");
            }

            check_status(rt->shutdown(), "shutdown bf16 runtime");
        }

        {
            EnvGuard g_shared("SHELF_MCU_SHARED_WGP");
            StateBank shared_states, iso_states;
            auto shared_desc = model.build_desc(shared_states, false, false);
            auto iso_desc = model.build_desc(iso_states, false, false);

            setenv("SHELF_MCU_SHARED_WGP", "1", 1);
            auto rt_sh_res = Inkling2McuDecodeRuntime::create(shared_desc, nullptr);
            check_status(rt_sh_res.status(), "create shared-WGP runtime");
            auto rt_sh = rt_sh_res.release();
            check(rt_sh->shared_wgp(), "expected shared-WGP mode enabled");
            const uint32_t sh_grid = rt_sh->active_grid();
            std::vector<float> sh_logits(kUnpaddedVocab);
            check_status(rt_sh->run_logits(9u, 0u, sh_logits.data(), nullptr), "shared run_logits");
            shared_states.reset();
            auto sh_burst = rt_sh->run_greedy_burst(9u, 0u, 16u, std::nullopt, 64u, nullptr);
            check_status(sh_burst.status(), "shared burst 16");
            check_status(rt_sh->shutdown(), "shutdown shared-WGP runtime");

            setenv("SHELF_MCU_SHARED_WGP", "0", 1);
            auto rt_iso_res = Inkling2McuDecodeRuntime::create(iso_desc, nullptr);
            check_status(rt_iso_res.status(), "create isolated-WGP runtime");
            auto rt_iso = rt_iso_res.release();
            check(!rt_iso->shared_wgp(), "expected isolated-WGP mode");
            const uint32_t iso_grid = rt_iso->active_grid();
            check(iso_grid < sh_grid && iso_grid > 0u, "isolated grid smaller than shared grid");
            std::printf("[shared_vs_iso] shared_grid=%u isolated_grid=%u\n", sh_grid, iso_grid);
            std::vector<float> iso_logits(kUnpaddedVocab);
            check_status(rt_iso->run_logits(9u, 0u, iso_logits.data(), nullptr), "isolated run_logits");
            iso_states.reset();
            auto iso_burst = rt_iso->run_greedy_burst(9u, 0u, 16u, std::nullopt, 64u, nullptr);
            check_status(iso_burst.status(), "isolated burst 16");
            check_status(rt_iso->shutdown(), "shutdown isolated-WGP runtime");

            check(sh_logits == iso_logits, "shared-WGP and isolated-WGP logits must be bit-identical");
            check(sh_burst.value() == iso_burst.value(), "shared-WGP and isolated-WGP burst must match");
        }

        {
            StateBank mcu_states, ref_states;
            auto mcu_desc = model.build_desc(mcu_states, true, true);
            auto ref_desc = model.build_desc(ref_states, true, true);
            auto rt_res = Inkling2McuDecodeRuntime::create(mcu_desc, nullptr);
            check_status(rt_res.status(), "create int8_w32 full0 runtime after shutdown");
            auto rt = rt_res.release();
            std::vector<float> mcu_logits(kUnpaddedVocab);
            const std::array<uint32_t, 3> toks{2u, 99u, 200u};
            for (uint32_t pos = 0u; pos < toks.size(); ++pos) {
                auto ref_logits = run_reference_decode(ref_desc, ref_scratch, toks[pos], static_cast<int>(pos));
                check_status(rt->run_logits(toks[pos], pos, mcu_logits.data(), nullptr), "run_logits int8_w32");
                assert_parity(ref_logits, mcu_logits, "int8_w32_full0");
            }
            check_status(rt->shutdown(), "shutdown int8_w32 runtime");
        }

        {
            StateBank mcu_states, ref_states;
            auto mcu_desc = model.build_desc(mcu_states, false, false, true);
            auto ref_desc = model.build_desc(ref_states, false, false, true);
            auto rt_res = Inkling2McuDecodeRuntime::create(mcu_desc, nullptr);
            check_status(rt_res.status(), "create rotg4 runtime");
            auto rt = rt_res.release();
            std::vector<float> mcu_logits(kUnpaddedVocab);
            const std::array<uint32_t, 5> toks{1u, 17u, 42u, 128u, 249u};
            for (uint32_t pos = 0u; pos < toks.size(); ++pos) {
                auto ref_logits = run_reference_decode(ref_desc, ref_scratch, toks[pos], static_cast<int>(pos));
                check_status(rt->run_logits(toks[pos], pos, mcu_logits.data(), nullptr), "run_logits rotg4 early");
                assert_parity(ref_logits, mcu_logits, "rotg4_early");
            }
            for (uint32_t pos = 5u; pos <= 70u; ++pos) {
                const uint32_t tok = (pos * 13u + 7u) % kUnpaddedVocab;
                auto ref_logits = run_reference_decode(ref_desc, ref_scratch, tok, static_cast<int>(pos));
                check_status(rt->run_logits(tok, pos, mcu_logits.data(), nullptr), "run_logits rotg4 long");
                if (pos == 35u || pos == 70u) {
                    assert_parity(ref_logits, mcu_logits, pos == 35u ? "rotg4_multisplit_35" : "rotg4_swa_wrap_70");
                }
            }
            mcu_states.reset();
            std::vector<uint32_t> expected_seq16;
            uint32_t cur = 3u;
            for (uint32_t step = 0u; step < 16u; ++step) {
                check_status(rt->run_logits(cur, step, mcu_logits.data(), nullptr), "rotg4 seq16 run_logits");
                cur = argmax_vec(mcu_logits);
                expected_seq16.push_back(cur);
            }
            mcu_states.reset();
            auto burst16_res = rt->run_greedy_burst(3u, 0u, 16u, std::nullopt, 96u, nullptr);
            check_status(burst16_res.status(), "rotg4 run_greedy_burst 16");
            check(burst16_res.value() == expected_seq16, "rotg4 16-step greedy burst matches run_logits sequence");
            check_status(rt->shutdown(), "shutdown rotg4 runtime");
        }

        {
            StateBank meta_states;
            auto meta_desc = model.build_desc(meta_states, false, false, false);
            auto rt_res = Inkling2McuDecodeRuntime::create(meta_desc, nullptr);
            check_status(rt_res.status(), "create meta-guard runtime");
            auto rt = rt_res.release();

            auto cpu_entropy = [](const std::vector<float>& lg) -> float {
                float mx = -1e30f;
                for (float v : lg) if (v > mx) mx = v;
                double z = 0.0, s = 0.0;
                for (float v : lg) {
                    const float d = v - mx;
                    if (d > -25.0f) {
                        const double e = std::exp(static_cast<double>(d));
                        z += e;
                        s += e * static_cast<double>(-d);
                    }
                }
                return static_cast<float>(std::log(z) + s / z);
            };

            auto cpu_margin = [](const std::vector<float>& lg) -> float {
                float m1 = -1e30f, m2 = -1e30f;
                for (float v : lg) {
                    if (v > m1) { m2 = m1; m1 = v; }
                    else if (v > m2) { m2 = v; }
                }
                return m1 - m2;
            };

            Inkling2McuMetaPolicy pol{};
            pol.enabled = 1u;
            pol.tok_thinking = 10u;
            pol.tok_text = 11u;
            pol.tok_end_msg = 12u;
            pol.s1_start = 18u;
            pol.s1_t_cap = 20u;
            pol.s1_rep_cap = 10u;
            pol.end_min_t = 18u;
            pol.s1_h_th = 0.0f;
            pol.s1_h3cos_th = 1.1f;
            pol.s1_ep_th = 5.0f;
            pol.end_h_th = 0.0f;
            pol.end_h3cos_th = 1.1f;
            pol.end_ep_th = 5.0f;
            pol.stop_on_decision = 1u;
            const std::array<uint32_t, 2> ep_ids{20u, 21u};
            check_status(rt->configure_meta_guard(pol, ep_ids, nullptr), "configure meta guard");
            check(rt->meta_guard_enabled(), "meta guard must be enabled");

            std::vector<float> lg(kUnpaddedVocab);
            uint32_t pos = 0u;
            check_status(rt->run_logits(10u, pos++, lg.data(), nullptr), "meta start thinking");
            auto snap = rt->meta_snapshot();
            check(snap.in_thinking == 1u && snap.think_steps == 0u, "meta entered thinking");

            const std::array<uint32_t, 20> seq{
                20u, 31u, 32u, 33u, 34u, 35u, 36u, 37u,
                20u, 31u, 32u, 33u, 34u, 35u, 36u, 37u,
                21u, 40u, 41u, 42u
            };
            for (uint32_t i = 0u; i < seq.size(); ++i) {
                check_status(rt->run_logits(seq[i], pos++, lg.data(), nullptr), "meta step");
                snap = rt->meta_snapshot();
                const float ref_h = cpu_entropy(lg);
                const float ref_m = cpu_margin(lg);
                check(std::fabs(snap.last_h - ref_h) < 1e-3f, "GPU meta entropy matches CPU reference");
                check(std::fabs(snap.last_margin - ref_m) < 1e-3f, "GPU meta margin matches CPU reference");
            }
            check(snap.think_steps == 20u, "meta think_steps == 20");
            check(snap.ep_count == 3u, "meta ep_count == 3");
            check(snap.h3cos_count == 4u, "meta h3cos_count == 4");
            check(snap.rep8_max == 2u, "meta rep8_max == 2");
            check(snap.flagged == 1u, "meta flagged == 1");
            check(snap.decision == kInkling2McuMetaDecisionAbstainCap, "meta triggered cap decision");

            std::vector<Inkling2McuMetaFrame> ring;
            check_status(rt->meta_ring_snapshot(ring, nullptr), "meta ring snapshot");
            check(ring.size() == 21u, "meta ring has 21 frames");
            check(ring.front().token == 10u, "meta ring first token");
            check(ring.back().token == 42u && ring.back().decision == kInkling2McuMetaDecisionAbstainCap,
                  "meta ring last frame decision");
            check(std::fabs(ring.back().margin - snap.last_margin) < 1e-5f, "meta ring margin matches state");

            pol.s1_t_cap = 100u;
            check_status(rt->configure_meta_guard(pol, ep_ids, nullptr), "reconfigure meta guard drift");
            meta_states.reset();
            pos = 0u;
            check_status(rt->run_logits(10u, pos++, lg.data(), nullptr), "meta drift start");
            for (uint32_t i = 0u; i < 18u; ++i) {
                check_status(rt->run_logits(seq[i], pos++, lg.data(), nullptr), "meta drift step");
            }
            snap = rt->meta_snapshot();
            check(snap.decision == kInkling2McuMetaDecisionContinue, "meta drift still continue before end_msg");
            check_status(rt->run_logits(12u, pos++, lg.data(), nullptr), "meta drift end_msg");
            snap = rt->meta_snapshot();
            check(snap.in_thinking == 0u, "meta exited thinking on end_msg");
            check(snap.decision == kInkling2McuMetaDecisionAbstainDrift, "meta triggered drift decision on end_msg");

            pol.s1_t_cap = 20u;
            pol.s1_ep_th = 0.0f;
            check_status(rt->configure_meta_guard(pol, ep_ids, nullptr), "configure burst meta interrupt");
            meta_states.reset();
            Inkling2McuBurstOptions bopts{};
            bopts.max_steps = 40u;
            bopts.temperature = 0.8f;
            bopts.top_p = 0.9f;
            bopts.top_k = 32u;
            bopts.seed = 12345ull;
            bopts.stop_on_eos = false;
            bopts.stop_on_meta_decision = true;
            uint64_t rng1 = bopts.seed;
            auto bres1 = rt->run_burst(10u, 0u, bopts, std::nullopt, 96u, rng1, nullptr);
            check_status(bres1.status(), "sampled burst with MCU interrupt");
            const auto btoks1 = bres1.value();
            check(btoks1.size() == 20u, "MCU interrupted sampled burst exactly at cap=20");
            for (uint32_t t : btoks1) check(t < kUnpaddedVocab, "sampled token within vocab");
            snap = rt->meta_snapshot();
            check(snap.decision == kInkling2McuMetaDecisionAbstainCap, "burst MCU decision == AbstainCap");
            check(snap.think_steps == 20u, "burst MCU think_steps == 20");
            check_status(rt->meta_ring_snapshot(ring, nullptr), "burst meta ring snapshot");
            check(ring.size() == 20u, "burst meta ring has 20 frames");
            check(ring.back().decision == kInkling2McuMetaDecisionAbstainCap, "burst ring last decision");

            check_status(rt->reset_meta_guard(nullptr), "reset meta guard for determinism");
            meta_states.reset();
            uint64_t rng2 = bopts.seed;
            auto bres2 = rt->run_burst(10u, 0u, bopts, std::nullopt, 96u, rng2, nullptr);
            check_status(bres2.status(), "sampled burst determinism run");
            check(bres2.value() == btoks1 && rng2 == rng1, "GPU sampled burst is deterministic");

            std::vector<float> mid_w(kInkling2McuHidden, 0.0f);
            for (size_t i = 0u; i < kInkling2McuHidden; ++i) {
                mid_w[i] = ((i & 1u) == 0u) ? 0.02f : -0.01f;
            }
            pol.s1_t_cap = 100u;
            check_status(rt->configure_meta_guard(pol, ep_ids, nullptr), "reconfigure guard for mid-probe parity");
            check_status(rt->configure_mid_probe(mid_w, 0.0f, 1e6f, 5u, nullptr), "configure non-aborting mid probe");
            check(rt->mid_probe_enabled(), "mid probe must be enabled");
            meta_states.reset();
            auto mid_parity_res = rt->run_greedy_burst(3u, 0u, 16u, std::nullopt, 96u, nullptr);
            check_status(mid_parity_res.status(), "mid-split greedy burst 16");
            check_status(rt->configure_mid_probe({}, 0.0f, 0.0f, 0u, nullptr), "disable mid probe for baseline");
            meta_states.reset();
            auto base_parity_res = rt->run_greedy_burst(3u, 0u, 16u, std::nullopt, 96u, nullptr);
            check_status(base_parity_res.status(), "baseline greedy burst 16");
            check(mid_parity_res.value() == base_parity_res.value(),
                  "2-stage visit-40 split backbone matches single-launch backbone bit-exactly");

            check_status(rt->configure_meta_guard(pol, ep_ids, nullptr), "reconfigure guard for mid-probe abort");
            check_status(rt->configure_mid_probe(mid_w, 10.0f, 0.5f, 5u, nullptr), "configure aborting mid probe");
            meta_states.reset();
            Inkling2McuBurstOptions mopts{};
            mopts.max_steps = 30u;
            mopts.temperature = 0.7f;
            mopts.top_p = 0.95f;
            mopts.seed = 777ull;
            mopts.stop_on_eos = false;
            mopts.stop_on_meta_decision = true;
            uint64_t mrng = mopts.seed;
            auto mid_abort_res = rt->run_burst(10u, 0u, mopts, std::nullopt, 96u, mrng, nullptr);
            check_status(mid_abort_res.status(), "mid-token probe abort burst");
            const auto mid_toks = mid_abort_res.value();
            const auto msnap = rt->meta_snapshot();
            check(msnap.decision == kInkling2McuMetaDecisionMidProbeAbort, "mid-token MCU triggered MidProbeAbort");
            check(msnap.mid_probe_count == 5u && mid_toks.size() == 5u,
                  "mid-token MCU skipped Coda+LM-head on step 5 and stopped burst");
            check(std::isfinite(msnap.last_mid_cos) && std::isfinite(msnap.last_aux), "mid-probe metrics finite");
            check_status(rt->meta_ring_snapshot(ring, nullptr), "mid-abort ring snapshot");
            check(!ring.empty() && ring.back().decision == kInkling2McuMetaDecisionMidProbeAbort &&
                      (ring.back().flags & ::shelf::runtime::gpu_mcu::kMcuMetaFrameFlagMidAbort) != 0u,
                  "mid-abort ring records MidProbeAbort frame");

            std::printf("[meta_guard] last_h=%.4f last_m=%.4f h3cos_mean=%.4f mid_cos=%.4f mid_aux=%.3f dec=%u burst=%zu mid_abort=%zu\n",
                        snap.last_h, snap.last_margin,
                        snap.h3cos_count ? (snap.h3cos_sum / static_cast<float>(snap.h3cos_count)) : 0.0f,
                        msnap.last_mid_cos, msnap.last_aux, msnap.decision, btoks1.size(), mid_toks.size());

            check_status(rt->configure_mid_probe({}, 0.0f, 0.0f, 0u, nullptr), "disable mid probe for rewind tests");
            check_status(rt->configure_recov_probe({}, 0.0f, 0.0f, nullptr), "disable recov probe for rewind tests");
            pol.enabled = 0u;
            check_status(rt->configure_meta_guard(pol, ep_ids, nullptr), "disable meta guard for raw rewind test");
            meta_states.reset();
            auto pre_res = rt->run_greedy_burst(3u, 0u, 6u, std::nullopt, 96u, nullptr);
            check_status(pre_res.status(), "rewind prefix 6 steps");
            const uint32_t branch_in_tok = pre_res.value().back();
            check_status(rt->capture_conv_snapshot(0u, 6u, nullptr), "capture conv snapshot at pos=6");
            auto orig_long_res = rt->run_greedy_burst(branch_in_tok, 6u, 22u, std::nullopt, 96u, nullptr);
            check_status(orig_long_res.status(), "orig 22 steps past history_ring");
            const auto& orig_long = orig_long_res.value();
            check(orig_long.size() == 22u, "orig 22 steps length");

            check_status(rt->restore_conv_snapshot(0u, 6u, nullptr), "restore conv snapshot at pos=6");
            auto rewound_res = rt->run_greedy_burst(branch_in_tok, 6u, 22u, std::nullopt, 96u, nullptr);
            check_status(rewound_res.status(), "rewound 22 steps");
            check(rewound_res.value() == orig_long,
                  "conv+kv rewind reproduces 22 steps bit-exactly past history_ring wrap");

            check_status(rt->restore_conv_snapshot(0u, 6u, nullptr), "restore conv snapshot for top2 logits ref");
            std::vector<float> ref_lg(kUnpaddedVocab);
            check_status(rt->run_logits(branch_in_tok, 6u, ref_lg.data(), nullptr), "ref logits at branch point");
            uint32_t ref_top1 = 0u;
            uint32_t ref_top2 = 0u;
            float best1 = -1e30f;
            float best2 = -1e30f;
            for (uint32_t v = 0u; v < kUnpaddedVocab; ++v) {
                if (ref_lg[v] > best1) {
                    best2 = best1;
                    ref_top2 = ref_top1;
                    best1 = ref_lg[v];
                    ref_top1 = v;
                } else if (ref_lg[v] > best2) {
                    best2 = ref_lg[v];
                    ref_top2 = v;
                }
            }
            check(ref_top1 == orig_long[0], "orig branch token matches ref top1");

            check_status(rt->restore_conv_snapshot(0u, 6u, nullptr), "restore conv snapshot for forced branch");
            Inkling2McuBurstOptions branch_opts{};
            branch_opts.max_steps = 8u;
            branch_opts.temperature = 0.0f;
            branch_opts.stop_on_eos = false;
            branch_opts.stop_on_meta_decision = false;
            branch_opts.initial_ban_tokens[0] = orig_long[0];
            branch_opts.initial_ban_count = 1u;
            uint64_t br_rng = 0ull;
            auto forced_res = rt->run_burst(branch_in_tok, 6u, branch_opts, std::nullopt, 96u, br_rng, nullptr);
            check_status(forced_res.status(), "forced branch burst");
            check(forced_res.value().size() == 8u && forced_res.value()[0] == ref_top2 &&
                      forced_res.value()[0] != orig_long[0],
                  "forced branch selects exact top-2 token and continues");

            Inkling2McuMetaPolicy rpol{};
            rpol.enabled = 1u;
            rpol.tok_thinking = 10u;
            rpol.tok_text = 11u;
            rpol.tok_end_msg = 12u;
            rpol.s1_start = 17u;
            rpol.s1_t_cap = 18u;
            rpol.s1_rep_cap = 100u;
            rpol.end_min_t = 100u;
            rpol.s1_h_th = 0.0f;
            rpol.s1_h3cos_th = 1.1f;
            rpol.s1_ep_th = 0.0f;
            rpol.end_h_th = 0.0f;
            rpol.end_h3cos_th = 1.1f;
            rpol.end_ep_th = 0.0f;
            rpol.stop_on_decision = 1u;
            rpol.rewind_enabled = 1u;
            rpol.max_rewinds = 2u;
            rpol.snap_interval = 10u;
            rpol.branch_max_ban = 3u;
            rpol.branch_temp_boost = 0.0f;
            check_status(rt->configure_meta_guard(rpol, ep_ids, nullptr), "configure autonomous rewind+branch");
            meta_states.reset();
            auto auto_rb_res = rt->run_greedy_burst(10u, 0u, 30u, std::nullopt, 96u, nullptr);
            check_status(auto_rb_res.status(), "autonomous rewind+branch burst");
            const auto auto_rb_snap = rt->meta_snapshot();
            check(auto_rb_snap.rewind_count == 2u, "autonomous rewind+branch executed 2 rewinds");
            check(auto_rb_snap.decision == kInkling2McuMetaDecisionAbstainCap,
                  "autonomous rewind+branch stops with AbstainCap after max_rewinds");
            check(auto_rb_res.value().size() == 18u, "autonomous rewind+branch final output length == s1_t_cap");
            check_status(rt->meta_ring_snapshot(ring, nullptr), "autonomous rewind+branch ring");
            uint32_t rb_events = 0u;
            uint32_t snap_events = 0u;
            for (const auto& fr : ring) {
                if (fr.decision == kInkling2McuMetaDecisionRewindBranch &&
                    (fr.flags & ::shelf::runtime::gpu_mcu::kMcuMetaFrameFlagRewindBranch) != 0u) {
                    ++rb_events;
                }
                if ((fr.flags & ::shelf::runtime::gpu_mcu::kMcuMetaFrameFlagSnapshot) != 0u) {
                    ++snap_events;
                }
            }
            check(rb_events == 2u && snap_events >= 1u, "meta ring records snapshot and 2 RewindBranch events");

            std::vector<float> recov_w(kInkling2McuHidden, 0.0f);
            for (size_t i = 0u; i < kInkling2McuHidden; ++i) {
                recov_w[i] = ((i & 1u) == 0u) ? 0.01f : 0.02f;
            }
            Inkling2McuMetaPolicy p2pol = rpol;
            p2pol.s1_start = 100u;
            p2pol.s1_t_cap = 100u;
            p2pol.rewind_enabled = 0u;
            check_status(rt->configure_meta_guard(p2pol, ep_ids, nullptr), "configure 2-axis probe unrecoverable");
            check_status(rt->configure_mid_probe(mid_w, 10.0f, 0.5f, 4u, nullptr), "2-axis bad high");
            check_status(rt->configure_recov_probe(recov_w, -10.0f, 0.5f, nullptr), "2-axis recov low");
            check(rt->recov_probe_enabled(), "recov probe enabled");
            meta_states.reset();
            auto p2_abort_res = rt->run_greedy_burst(10u, 0u, 20u, std::nullopt, 96u, nullptr);
            check_status(p2_abort_res.status(), "2-axis unrecoverable burst");
            const auto p2_abort_snap = rt->meta_snapshot();
            check(p2_abort_snap.decision == kInkling2McuMetaDecisionMidProbeAbort &&
                      p2_abort_snap.rewind_count == 0u && p2_abort_res.value().size() == 4u,
                  "2-axis (bad high, recov low) -> MidProbeAbort without rewind");

            check_status(rt->configure_meta_guard(p2pol, ep_ids, nullptr), "configure 2-axis probe recoverable host");
            check_status(rt->configure_mid_probe(mid_w, 10.0f, 0.5f, 4u, nullptr), "2-axis bad high host");
            check_status(rt->configure_recov_probe(recov_w, 10.0f, 0.5f, nullptr), "2-axis recov high host");
            meta_states.reset();
            auto p2_host_res = rt->run_greedy_burst(10u, 0u, 20u, std::nullopt, 96u, nullptr);
            check_status(p2_host_res.status(), "2-axis recoverable host burst");
            const auto p2_host_snap = rt->meta_snapshot();
            check(p2_host_snap.decision == kInkling2McuMetaDecisionRewindBranch &&
                      p2_host_snap.rewind_count == 0u && p2_host_res.value().size() == 4u,
                  "2-axis (bad high, recov high, rewind_enabled=0) -> DecisionRewindBranch");

            p2pol.rewind_enabled = 1u;
            p2pol.max_rewinds = 1u;
            p2pol.snap_interval = 2u;
            p2pol.branch_max_ban = 2u;
            check_status(rt->configure_meta_guard(p2pol, ep_ids, nullptr), "configure 2-axis probe autonomous rewind");
            check_status(rt->configure_mid_probe(mid_w, 10.0f, 0.5f, 4u, nullptr), "2-axis bad high auto");
            check_status(rt->configure_recov_probe(recov_w, 10.0f, 0.5f, nullptr), "2-axis recov high auto");
            meta_states.reset();
            auto p2_auto_res = rt->run_greedy_burst(10u, 0u, 20u, std::nullopt, 96u, nullptr);
            check_status(p2_auto_res.status(), "2-axis recoverable autonomous burst");
            const auto p2_auto_snap = rt->meta_snapshot();
            check(p2_auto_snap.rewind_count == 1u &&
                      p2_auto_snap.decision == kInkling2McuMetaDecisionMidProbeAbort,
                  "2-axis (bad high, recov high, rewind_enabled=1) -> autonomous mid-token rewind then abort");
            check(std::isfinite(p2_auto_snap.last_recov), "2-axis last_recov finite");
            std::printf("[rewind_branch+2axis] top1=%u top2=%u auto_rw=%u p2_dec=(%u,%u,%u) p2_rw=%u\n",
                        ref_top1, ref_top2, auto_rb_snap.rewind_count,
                        p2_abort_snap.decision, p2_host_snap.decision, p2_auto_snap.decision,
                        p2_auto_snap.rewind_count);
            check_status(rt->shutdown(), "shutdown meta-guard runtime");
        }

        std::puts("test_inkling2_mcu_gpu: PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_inkling2_mcu_gpu FAIL: %s\n", e.what());
        return 1;
    }
}
