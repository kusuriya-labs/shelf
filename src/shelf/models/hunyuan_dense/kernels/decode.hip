#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/kernels/device/quant_dequant.h>
#include <shelf/kernels/device/softmax.h>
#include <shelf/kernels/device/wave32_reduce.h>
#include <shelf/models/hunyuan_dense/kernels/decode.h>
#include <shelf/kernels/fused/exl3/group_body.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/quantization/codec/e4m3_detail.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace shelf::kernel {
namespace {
using namespace exl3_detail::mul24;

constexpr float kFp8Max = 448.0f;
constexpr float kInvFp8Max = 1.0f / 448.0f;
constexpr float kLog2E = 1.4426950408889634f;
constexpr uint32_t kMegaThreads = 256u;

__device__ __forceinline__ float mega_fast_exp2(float x) {
    return device::fast_exp2_f32(x);
}

__device__ __forceinline__ float mega_fast_rcp(float x) {
    return device::fast_rcp_f32(x);
}

__device__ __forceinline__ uint32_t mega_fp8_encode_x4(float x0, float x1, float x2, float x3) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    auto sat = [](float x) -> float {
        const uint32_t bits = __float_as_uint(x);
        const bool is_nan = (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
        return is_nan ? x : __builtin_amdgcn_fmed3f(x, kFp8Max, -kFp8Max);
    };
    uint32_t packed = __builtin_amdgcn_cvt_pk_fp8_f32(sat(x0), sat(x1), 0u, false);
    packed = __builtin_amdgcn_cvt_pk_fp8_f32(sat(x2), sat(x3), packed, true);
    return packed;
#else
    return static_cast<uint32_t>(::shelf::quantization::codec::device::e4m3_encode_u8(x0)) |
           (static_cast<uint32_t>(::shelf::quantization::codec::device::e4m3_encode_u8(x1)) << 8u) |
           (static_cast<uint32_t>(::shelf::quantization::codec::device::e4m3_encode_u8(x2)) << 16u) |
           (static_cast<uint32_t>(::shelf::quantization::codec::device::e4m3_encode_u8(x3)) << 24u);
#endif
}

__device__ __forceinline__ float4 mega_fp8_decode_x4(uint32_t w) {
    return device::dequant_fp8x4_f32(w);
}

template <class T>
__device__ __forceinline__ T vector_live(T value) {
    asm volatile("" : "+v"(value));
    return value;
}

__device__ __forceinline__ float rounded(float v) { return round_bf16(v); }

__device__ __forceinline__ float wave_sum_f32(float x) {
    return device::wave32_sum(x);
}

__device__ __forceinline__ float wave_max_f32(float x) {
    return device::wave32_max(x);
}

__device__ __forceinline__ float4 restore(const PlamoExl3Projection& p, uint32_t head) {
    const uint32_t lane = threadIdx.x & 31u, col = head * 128u + lane * 4u;
    float4 v{};
    for (uint32_t z = 0; z < p.splits; ++z) {
        auto t = *reinterpret_cast<const float4*>(p.yprime + z * p.n + col);
        v.x += t.x;
        v.y += t.y;
        v.z += t.z;
        v.w += t.w;
    }
    exl3_detail::fwht128(v.x, v.y, v.z, v.w, lane);
    v.x = rounded((v.x * kInvSqrt128) * f16_bits_to_f32(p.svh[col]));
    v.y = rounded((v.y * kInvSqrt128) * f16_bits_to_f32(p.svh[col + 1]));
    v.z = rounded((v.z * kInvSqrt128) * f16_bits_to_f32(p.svh[col + 2]));
    v.w = rounded((v.w * kInvSqrt128) * f16_bits_to_f32(p.svh[col + 3]));
    return v;
}

__device__ __forceinline__ float4 restore_raw(const float* yprime, const uint16_t* svh,
                                              uint32_t n, uint32_t splits, uint32_t head) {
    const uint32_t lane = threadIdx.x & 31u, col = head * 128u + lane * 4u;
    float4 v{};
    for (uint32_t z = 0u; z < splits; ++z) {
        const float4 t = *reinterpret_cast<const float4*>(yprime + static_cast<size_t>(z) * n + col);
        v.x += t.x;
        v.y += t.y;
        v.z += t.z;
        v.w += t.w;
    }
    exl3_detail::fwht128(v.x, v.y, v.z, v.w, lane);
    v.x = rounded((v.x * kInvSqrt128) * f16_bits_to_f32(svh[col]));
    v.y = rounded((v.y * kInvSqrt128) * f16_bits_to_f32(svh[col + 1u]));
    v.z = rounded((v.z * kInvSqrt128) * f16_bits_to_f32(svh[col + 2u]));
    v.w = rounded((v.w * kInvSqrt128) * f16_bits_to_f32(svh[col + 3u]));
    return v;
}

__device__ __forceinline__ void rotate_raw(const uint16_t* suh, int8_t* codes, float* scales,
                                           uint32_t head, float4 v) {
    const uint32_t lane = threadIdx.x & 31u, col = head * 128u + lane * 4u;
    v.x *= f16_bits_to_f32(suh[col]);
    v.y *= f16_bits_to_f32(suh[col + 1u]);
    v.z *= f16_bits_to_f32(suh[col + 2u]);
    v.w *= f16_bits_to_f32(suh[col + 3u]);
    asm("" : "+v"(v.x), "+v"(v.y), "+v"(v.z), "+v"(v.w));
    exl3_detail::fwht128(v.x, v.y, v.z, v.w, lane);
    v.x *= kInvSqrt128;
    v.y *= kInvSqrt128;
    v.z *= kInvSqrt128;
    v.w *= kInvSqrt128;
    float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    peak = wave_max_f32(peak);
    const float scale = peak / 127.f;
    auto code = [=](float x) -> uint32_t {
        return scale > 0.f ? static_cast<uint32_t>(static_cast<int>(
                                 fminf(127.f, fmaxf(-128.f, rintf(__fdiv_rn(x, scale)))))) &
                                 255u
                           : 0u;
    };
    *reinterpret_cast<uint32_t*>(codes + col) =
        code(v.x) | (code(v.y) << 8u) | (code(v.z) << 16u) | (code(v.w) << 24u);
    if (!lane) scales[head] = scale;
}

__device__ __forceinline__ void rotate(const PlamoExl3Projection& p, uint32_t head, float4 v) {
    rotate_raw(p.suh, p.codes, p.scales, head, v);
}

__global__ __launch_bounds__(256) void hymt_norm_rotate(PlamoExl3ProjectionGroup g, const bf16_t* x,
                                                        const bf16_t* w, float eps) {
    __shared__ float partial[256];
    const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    float sum = 0;
    for (uint32_t i = tid; i < g.k; i += 256) {
        const float v = bf16_to_f32(x[i]);
        sum += v * v;
    }
    partial[tid] = sum;
    __syncthreads();
    for (uint32_t s = 128; s; s >>= 1) {
        if (tid < s)
            partial[tid] += partial[tid + s];
        __syncthreads();
    }
    const uint32_t head = blockIdx.x * 8 + wave;
    if (head >= g.k / 128)
        return;
    const float inv = rsqrtf(partial[0] / g.k + eps);
    auto norm = [&](uint32_t j) {
        const uint32_t i = head * 128 + lane * 4 + j;
        return rounded(rounded(bf16_to_f32(x[i]) * inv) * bf16_to_f32(w[i]));
    };
    rotate(g.p[blockIdx.y], head, {norm(0), norm(1), norm(2), norm(3)});
}

__device__ __forceinline__ int32_t hymt_sdot4(int32_t a, int32_t b, int32_t c) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

template <class T>
__device__ __forceinline__ T* readfirstlane_ptr(T* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32u));
    return reinterpret_cast<T*>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u));
#else
    return p;
#endif
}

template <class T>
__device__ __forceinline__ T __attribute__((address_space(1)))* as_global_ptr(T* p) {
    return (T __attribute__((address_space(1)))*)(p);
}

template <uint32_t WAVES>
__device__ __forceinline__ void gemv_exl3_4bit_m1(
    const int8_t* __restrict__ codes_in,
    const float* __restrict__ scales_in,
    const uint32_t* __restrict__ trellis_in,
    float* __restrict__ yprime_in,
    uint32_t n,
    uint32_t k,
    uint32_t groups_per_split,
    uint32_t tile_x,
    uint32_t tile_z) {
    const auto* __restrict__ codes = as_global_ptr(readfirstlane_ptr(codes_in));
    const auto* __restrict__ scales = as_global_ptr(readfirstlane_ptr(scales_in));
    const auto* __restrict__ trellis = as_global_ptr(readfirstlane_ptr(trellis_in));
    auto* __restrict__ yprime = as_global_ptr(readfirstlane_ptr(yprime_in));
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t nt = __builtin_amdgcn_readfirstlane(tile_x * WAVES + wave);
    const uint32_t n0 = nt * 16u;
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4u;

    const uint32_t g0 = __builtin_amdgcn_readfirstlane(tile_z * groups_per_split);
    const uint32_t g1 = __builtin_amdgcn_readfirstlane(min(k >> 7u, g0 + groups_per_split));
    if (g0 >= g1) {
        if (half == 0u) yprime[static_cast<size_t>(tile_z) * n + n0 + col] = 0.0f;
        return;
    }

    uint32_t bias_c = 0x80C0u;
    asm("" : "+v"(bias_c));

    const auto* tile_base = trellis + static_cast<size_t>(nt) * (k >> 4u) * 32u;
    const auto* wp1 = tile_base + static_cast<size_t>(g0 * 8u) * 32u + lane;
    uint32_t cur[4];
    uint32_t nxt[4];
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        cur[s] = wp1[s * 32u];
    }

    float accf = 0.0f;
    for (uint32_t g = g0; g < g1; ++g) {
        // Load current group's 128B activation vector (1 coalesced load across 32 lanes)
        // and scale BEFORE issuing nxt[0..3] DRAM prefetches.
        const int32_t my_a = reinterpret_cast<const int32_t __attribute__((address_space(1)))*>(
            codes + static_cast<size_t>(g) * 128u)[lane];
        const float sc = scales[g];
        int32_t dot = 0;
#pragma clang loop unroll(disable)
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            if (kh == 0u || g + 1u < g1) {
                wp1 += 128u;
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    nxt[s] = wp1[s * 32u];
                }
            }
            const uint32_t kh_lane = kh * 16u + half * 2u;
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t w1 = cur[s];
                const uint32_t w0 = static_cast<uint32_t>(
                    __shfl(static_cast<int>(w1), static_cast<int>((lane + 31u) & 31u)));
                const int32_t a0 = __shfl(my_a, static_cast<int>(kh_lane + s * 4u));
                const int32_t a1 = __shfl(my_a, static_cast<int>(kh_lane + s * 4u + 1u));
                const int32_t b1 = fast_pack4_b3_signed(
                    __builtin_amdgcn_ubfe(w1, 12u, 16u),
                    __builtin_amdgcn_ubfe(w1, 8u, 16u),
                    __builtin_amdgcn_ubfe(w1, 4u, 16u),
                    w1 & 0xFFFFu, bias_c);
                const uint32_t u_hi = __builtin_amdgcn_alignbit(w0, w1, 20u);
                const int32_t b0 = fast_pack4_b3_signed(
                    __builtin_amdgcn_ubfe(u_hi, 8u, 16u),
                    __builtin_amdgcn_ubfe(u_hi, 4u, 16u),
                    u_hi & 0xFFFFu,
                    w1 >> 16u, bias_c);
                dot = hymt_sdot4(a0, b0, dot);
                dot = hymt_sdot4(a1, b1, dot);
            }
            if (kh == 0u || g + 1u < g1) {
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) cur[s] = nxt[s];
            }
        }
        dot += __shfl_xor(dot, 16, 32);
        accf += static_cast<float>(dot) * sc;
    }
    if (half == 0u) {
        yprime[static_cast<size_t>(tile_z) * n + n0 + col] =
            accf * ::shelf::quantization::exl3::kExl3Int8GridStep;
    }
}

__global__ __launch_bounds__(128) void hymt_gemm(PlamoExl3ProjectionGroup g) {
    uint32_t tile = blockIdx.x;
    for (uint32_t i = 0; i < g.count; ++i) {
        const auto& p = g.p[i];
        const uint32_t blocks = p.n / 64, total = blocks * p.splits;
        if (tile < total) {
            gemv_exl3_4bit_m1<4u>(
                p.codes, p.scales, reinterpret_cast<const uint32_t*>(p.trellis), p.yprime,
                p.n, g.k, (g.k / 128 + p.splits - 1) / p.splits, tile % blocks, tile / blocks);
            return;
        }
        tile -= total;
    }
}

__global__ __launch_bounds__(256) void hymt_residual(PlamoExl3Projection p, const bf16_t* x,
                                                     bf16_t* dst) {
    const uint32_t head = blockIdx.x * 8 + threadIdx.x / 32;
    if (head >= p.n / 128)
        return;
    const float4 v = restore(p, head);
    const uint32_t col = head * 128 + (threadIdx.x % 32) * 4;
    auto add = [&](float a, uint32_t j) { return f32_to_bf16_rne_device(a + bf16_to_f32(x[col + j])); };
    *reinterpret_cast<ushort4*>(dst + col) = {add(v.x, 0), add(v.y, 1), add(v.z, 2), add(v.w, 3)};
}

__global__ __launch_bounds__(256) void hymt_swiglu(PlamoExl3ProjectionGroup gu,
                                                   PlamoExl3Projection down) {
    const uint32_t head = blockIdx.x * 8 + threadIdx.x / 32;
    if (head >= gu.p[0].n / 128)
        return;
    const float4 g = restore(gu.p[0], head), u = restore(gu.p[1], head);
    auto product = [](float g, float u) { return rounded(u * rounded(g / (1.f + __expf(-g)))); };
    rotate(down, head, {product(g.x, u.x), product(g.y, u.y), product(g.z, u.z), product(g.w, u.w)});
}

__global__ __launch_bounds__(256) void hymt_attention(HunyuanDecodeLayer a) {
    __shared__ alignas(16) float vec[3][128], accum[8][128];
    __shared__ float cs[64], sn[64], inv[2], maxima[8], sums[8];
    const uint32_t h = blockIdx.x, kh = h / 4, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint32_t pos = *a.position, slot = *a.slot;
    if (slot >= a.table.max_sequences || pos / a.kv.page_tokens >= a.table.block_table_stride)
        return;
    const auto* table = a.table.block_tables + size_t(slot) * a.table.block_table_stride;
    if (wave < 3)
        *reinterpret_cast<float4*>(vec[wave] + lane * 4) = restore(a.qkv.p[wave], wave == 0 ? h : kh);
    if (tid < 64) {
        const float angle = float(pos) * float(a.inv_freq[tid]);
        cs[tid] = rounded(cosf(angle));
        sn[tid] = rounded(sinf(angle));
    }
    __syncthreads();
    const uint32_t qk = tid / 128, d = tid % 128;
    const float lhs = rounded(vec[qk][d] * cs[d % 64]);
    const float rhs = rounded(vec[qk][d ^ 64] * sn[d % 64]);
    __syncthreads();
    vec[qk][d] = rounded(d < 64 ? lhs - rhs : lhs + rhs);
    __syncthreads();
    if (d == 0) {
        float sum = 0;
        for (uint32_t i = 0; i < 128; ++i)
            sum += vec[qk][i] * vec[qk][i];
        inv[qk] = rsqrtf(sum / 128.f + a.eps);
    }
    __syncthreads();
    vec[qk][d] =
        rounded(rounded(vec[qk][d] * inv[qk]) * bf16_to_f32((qk == 0 ? a.q_norm : a.k_norm)[d]));
    __syncthreads();
    const size_t base = size_t(a.layer) * a.kv.elems_per_layer + kh * 128;
    const uint32_t last_page = table[pos / a.kv.page_tokens];
    if (last_page >= a.kv.num_pages)
        return;
    if (h % 4 == 0 && tid < 128) {
        const size_t i = base + size_t(last_page) * a.kv.elems_per_page +
                         (pos % a.kv.page_tokens) * a.kv.elems_per_token + tid;
        a.kv.k_pool[i].data = f32_to_bf16_rne_device(vec[1][tid]);
        a.kv.v_pool[i].data = f32_to_bf16_rne_device(vec[2][tid]);
    }
    float sum = 0, mx = -FLT_MAX, acc[4]{}, q[4];
    for (uint32_t j = 0; j < 4; ++j)
        q[j] = vec[0][lane + j * 32];
    for (uint32_t logical = 0; logical <= pos / a.kv.page_tokens; ++logical) {
        const uint32_t page = table[logical];
        if (page >= a.kv.num_pages)
            return;
        const uint32_t start = logical * a.kv.page_tokens;
        const size_t page_base = base + size_t(page) * a.kv.elems_per_page;
        for (uint32_t off = wave; off < min(a.kv.page_tokens, pos - start + 1); off += 8) {
            const size_t i = page_base + off * a.kv.elems_per_token + lane;
            const bool current = start + off == pos;
            float score = 0, v[4];
            for (uint32_t j = 0; j < 4; ++j) {
                const float k = current ? vec[1][lane + j * 32] : bf16_to_f32(a.kv.k_pool[i + j * 32]);
                v[j] = current ? vec[2][lane + j * 32] : bf16_to_f32(a.kv.v_pool[i + j * 32]);
                score += q[j] * k;
            }
            for (uint32_t s = 16; s; s >>= 1)
                score += __shfl_xor(score, s);
            score *= a.scale;
            const float next = fmaxf(mx, score), alpha = __expf(mx - next), w = __expf(score - next);
            sum = sum * alpha + w;
            mx = next;
            for (uint32_t j = 0; j < 4; ++j)
                acc[j] = acc[j] * alpha + w * v[j];
        }
    }
    if (!lane) {
        sums[wave] = sum;
        maxima[wave] = mx;
    }
    for (uint32_t j = 0; j < 4; ++j)
        accum[wave][lane + 32 * j] = acc[j];
    __syncthreads();
    if (wave == 0) {
        float m = lane < 8 ? maxima[lane] : -FLT_MAX;
        for (uint32_t s = 16; s; s >>= 1)
            m = fmaxf(m, __shfl_xor(m, s));
        float4 r{};
        float denom = 0;
        for (uint32_t w = 0; w < 8; ++w) {
            const float weight = __expf(maxima[w] - m);
            denom += sums[w] * weight;
            auto v = *reinterpret_cast<const float4*>(accum[w] + lane * 4);
            r.x += v.x * weight;
            r.y += v.y * weight;
            r.z += v.z * weight;
            r.w += v.w * weight;
        }
        rotate(
            a.o.p[0], h,
            {rounded(r.x / denom), rounded(r.y / denom), rounded(r.z / denom), rounded(r.w / denom)});
    }
}

void gemm(const PlamoExl3ProjectionGroup& g, hipStream_t stream) {
    uint32_t blocks = 0;
    for (uint32_t i = 0; i < g.count; ++i)
        blocks += g.p[i].n / 64 * g.p[i].splits;
    hymt_gemm<<<blocks, 128, 0, stream>>>(g);
}

// ---------------------------------------------------------------------------
// Fused Batched Q/K RoPE + QK-Norm + KV-Append (BF16 and FP8 E4M3)
// ---------------------------------------------------------------------------
template <bool FP8_KV>
__global__ __launch_bounds__(128) void hymt_qk_rope_norm_kv_append_kernel(
    HunyuanQkRopeNormKvArgs a) {
    const uint32_t head_idx = (a.mode == 1u) ? (a.q_heads + blockIdx.x) : blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    if (row >= a.rows) return;

    const uint32_t pos = a.positions[row];
    const bool is_q = head_idx < a.q_heads;
    const uint32_t h = is_q ? head_idx : (head_idx - a.q_heads);

    __shared__ float s_x[128];
    __shared__ float s_cs[64];
    __shared__ float s_sn[64];
    __shared__ float s_sum[4];
    __shared__ float s_kmax[4];
    __shared__ float s_vmax[4];

    const bf16_t* src = is_q
        ? (a.q_in + static_cast<size_t>(row) * a.q_in_stride + static_cast<size_t>(h) * 128u)
        : (a.k_in + static_cast<size_t>(row) * a.k_in_stride + static_cast<size_t>(h) * 128u);
    s_x[tid] = bf16_to_f32(src[tid]);
    if (tid < 64u) {
        const float angle = static_cast<float>(pos) * static_cast<float>(a.inv_freq[tid]);
        s_cs[tid] = rounded(cosf(angle));
        s_sn[tid] = rounded(sinf(angle));
    }
    __syncthreads();

    const float lhs = rounded(s_x[tid] * s_cs[tid & 63u]);
    const float rhs = rounded(s_x[tid ^ 64u] * s_sn[tid & 63u]);
    const float rot = rounded(tid < 64u ? (lhs - rhs) : (lhs + rhs));
    float s_inv;
    if constexpr (FP8_KV) {
        // FP8 の量子化境界がずれないように、標準の 128 要素 RMSNorm と加算順をそろえる。
        // RoPE の相手側の読み取りが済んでから LDS を再利用する。
        __syncthreads();
        s_x[tid] = rot;
        __syncthreads();
        if (tid == 0u) {
            float sum = 0.0f;
            for (uint32_t i = 0u; i < 128u; ++i) sum += s_x[i] * s_x[i];
            s_sum[0] = rsqrtf(sum / 128.0f + a.eps);
        }
        __syncthreads();
        s_inv = s_sum[0];
    } else {
        const float wsum = wave_sum_f32(rot * rot);
        if (lane == 0u) s_sum[wave] = wsum;
        __syncthreads();
        s_inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / 128.0f + a.eps);
    }
    const bf16_t* norm_w = is_q ? a.q_norm : a.k_norm;
    const float norm_val = rounded(rounded(rot * s_inv) * bf16_to_f32(norm_w[tid]));
    const bf16_t norm_bf16{f32_to_bf16_rne_device(norm_val)};

    if (is_q) {
        a.q_out[static_cast<size_t>(row) * a.q_out_stride + static_cast<size_t>(h) * 128u + tid] = norm_bf16;
        return;
    }

    const uint32_t slot = a.slots[row];
    if (slot >= a.table.max_sequences) return;
    const uint32_t page_tokens = FP8_KV ? a.kv_fp8.page_tokens : a.kv_bf16.page_tokens;
    const uint32_t logical = pos / page_tokens;
    if (logical >= a.table.block_table_stride) return;
    const uint32_t page = a.table.block_tables[static_cast<size_t>(slot) * a.table.block_table_stride + logical];
    const uint32_t num_pages = FP8_KV ? a.kv_fp8.num_pages : a.kv_bf16.num_pages;
    if (page >= num_pages) return;
    const uint32_t off = pos % page_tokens;

    const bf16_t v_bf16 = a.v_in[static_cast<size_t>(row) * a.v_in_stride + static_cast<size_t>(h) * 128u + tid];
    if constexpr (!FP8_KV) {
        const size_t dst = static_cast<size_t>(a.layer) * a.kv_bf16.elems_per_layer +
                           static_cast<size_t>(page) * a.kv_bf16.elems_per_page +
                           static_cast<size_t>(off) * a.kv_bf16.elems_per_token +
                           static_cast<size_t>(h) * 128u + tid;
        a.kv_bf16.k_pool[dst] = norm_bf16;
        a.kv_bf16.v_pool[dst] = v_bf16;
    } else {
        const float kf = bf16_to_f32(norm_bf16);
        const float vf = bf16_to_f32(v_bf16);
        float km = wave_max_f32(fabsf(kf));
        float vm = wave_max_f32(fabsf(vf));
        if (lane == 0u) {
            s_kmax[wave] = km;
            s_vmax[wave] = vm;
        }
        __syncthreads();
        const float kpeak = fmaxf(fmaxf(s_kmax[0], s_kmax[1]), fmaxf(s_kmax[2], s_kmax[3]));
        const float vpeak = fmaxf(fmaxf(s_vmax[0], s_vmax[1]), fmaxf(s_vmax[2], s_vmax[3]));
        const float k_scale = (kpeak == 0.0f) ? 1.0f : (kpeak / kFp8Max);
        const float v_scale = (vpeak == 0.0f) ? 1.0f : (vpeak / kFp8Max);
        const size_t dst = static_cast<size_t>(a.layer) * a.kv_fp8.elems_per_layer +
                           static_cast<size_t>(page) * a.kv_fp8.elems_per_page +
                           static_cast<size_t>(off) * a.kv_fp8.elems_per_token +
                           static_cast<size_t>(h) * 128u + tid;
        a.kv_fp8.k_pool[dst] = ::shelf::quantization::codec::device::e4m3_encode_u8(kf / k_scale);
        a.kv_fp8.v_pool[dst] = ::shelf::quantization::codec::device::e4m3_encode_u8(vf / v_scale);
        if (tid == 0u) {
            const size_t si = ((static_cast<size_t>(a.layer) * a.kv_fp8.num_pages + page) *
                               page_tokens + off) * a.kv_fp8.kv_heads + h;
            a.kv_fp8.k_scale_pool[si] = k_scale;
            a.kv_fp8.v_scale_pool[si] = v_scale;
        }
    }
}

// ---------------------------------------------------------------------------
// High-Bandwidth Persistent Cooperative Megakernel for c=1 (BF16 & FP8 KV)
// ---------------------------------------------------------------------------
struct alignas(256) HunyuanMegaWorkspace {
    uint32_t arrival;
    uint32_t pad0[31];
    uint32_t epoch;
    uint32_t pad1[31];
    bf16_t hidden[4096];
    bf16_t residual[4096];
    alignas(16) int8_t codes[3][14336];
    alignas(16) float scales[3][14336 / 128];
    alignas(16) float accum[65536];
    struct alignas(16) Partial {
        float maximum, denominator;
        float4 values[32];
    };
    Partial attn_partials[128];
};
static_assert(sizeof(HunyuanMegaWorkspace) <= kHunyuanMegakernelWorkspaceBytes);

__device__ __forceinline__ void mega_grid_barrier(HunyuanMegaWorkspace& w, uint32_t grid_size, uint32_t epoch) {
    auto* gw = as_global_ptr(&w);
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t old = __scoped_atomic_fetch_add(
            &gw->arrival, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (old == epoch * grid_size - 1u) {
            __scoped_atomic_store_n(&gw->epoch, epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(&gw->epoch, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < epoch)
                __builtin_amdgcn_s_sleep(1);
            // epoch の release と同期してから、他の wave に到着を伝える。
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

template <uint32_t H, uint32_t F, bool FP8_KV>
__global__ __launch_bounds__(kMegaThreads) __attribute__((amdgpu_waves_per_eu(8)))
void hunyuan_persistent_decode_kernel(HunyuanMegakernelArgs a) {
    constexpr uint32_t kKv = H / 4u;
    constexpr uint32_t kQHeads = H / 128u;
    constexpr uint32_t kKvHeads = kKv / 128u;
    constexpr uint32_t kHGroups = H / 128u;
    constexpr uint32_t kFGroups = F / 128u;
    constexpr uint32_t kHGroupsPerCta = 8u;
    constexpr uint32_t kHNormCtasPerProj = kHGroups / kHGroupsPerCta;

    auto& w = *vector_live(static_cast<HunyuanMegaWorkspace*>(a.workspace));
    const uint32_t b = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t grid_size = a.grid_size;
    const uint32_t pos = vector_live(*a.positions);
    const uint32_t slot = *a.slots;
    const uint32_t page_tokens = vector_live(FP8_KV ? a.kv_fp8.page_tokens : a.kv_bf16.page_tokens);
    const uint32_t num_pages = vector_live(FP8_KV ? a.kv_fp8.num_pages : a.kv_bf16.num_pages);
    if (slot >= a.table.max_sequences || pos == UINT32_MAX || pos / page_tokens >= a.table.block_table_stride) {
        if (b == 0u && tid == 0u && a.error_word) atomicOr(a.error_word, 1u);
        return;
    }
    const uint32_t* table = vector_live(a.table.block_tables + static_cast<size_t>(slot) * a.table.block_table_stride);
    const uint32_t last_page = vector_live(table[pos / page_tokens]);
    if (last_page >= num_pages) {
        if (b == 0u && tid == 0u && a.error_word) atomicOr(a.error_word, 1u);
        return;
    }

    // With WG=256 (WAVES=8, 128 cols/block) and grid=128 (or 96 fallback):
    // 1.8B (H=2048, F=6144):
    //   grid=128: QKV=24*4=96, O=16*8=128, GU=96*1=96 (16 pipelined groups/block), Down=16*8=128, Attn=16*8=128
    //   grid=96 : QKV=24*4=96, O=16*6=96,  GU=96*1=96,                             Down=16*6=96,  Attn=16*6=96
    // 7B   (H=4096, F=14336):
    //   grid=128: QKV=48*2=96, O=32*4=128, GU=224*1=224,                           Down=32*4=128, Attn=32*4=128
    const bool wide_grid = (grid_size >= 128u);
    const uint32_t qkv_splits = (H == 2048u) ? 4u : 2u;
    const uint32_t o_splits = (H == 2048u) ? (wide_grid ? 8u : 6u) : (wide_grid ? 4u : 3u);
    const uint32_t gu_splits = 1u;
    const uint32_t down_splits = (H == 2048u) ? (wide_grid ? 8u : 6u) : (wide_grid ? 4u : 3u);
    const uint32_t long_split_k = (H == 2048u) ? (wide_grid ? 8u : 6u) : 4u;

    __shared__ alignas(16) union {
        bf16_t res[H];
        struct {
            float q[128];
            float k[128];
            float v[128];
            float acc[8][128];
            float cs[64];
            float sn[64];
            float sums[8];
            float maxima[8];
        } attn;
    } smem;
    __shared__ float s_wsum[8];

    const auto* weights = vector_live(a.weights);
    const auto* params = vector_live(a.params);
    const double* inv_freq = vector_live(a.inv_freq);
    auto* const error_word = vector_live(a.error_word);
    const float eps = vector_live(a.eps);
    const float scale = vector_live(a.scale);
    const uint32_t layer_count = vector_live(a.layer_count);
    uint32_t epoch = 0u;

    auto w_trellis = [&](uint16_t idx) { return reinterpret_cast<const uint32_t*>(weights[idx].payload.exl3.codes); };
    auto w_suh = [&](uint16_t idx) { return static_cast<const uint16_t*>(weights[idx].payload.exl3.suh); };
    auto w_svh = [&](uint16_t idx) { return static_cast<const uint16_t*>(weights[idx].payload.exl3.svh); };
    auto p_norm = [&](uint16_t idx) { return static_cast<const bf16_t*>(params[idx].device_ptr); };

    // Pre-loop: Layer 0 InputNorm + QKV rotate_in
    {
        const auto& l0 = a.layers[0];
        if (b < 3u * kHNormCtasPerProj) {
            const uint32_t proj = b / kHNormCtasPerProj;
            const uint32_t blk = b % kHNormCtasPerProj;
            float sum = 0.0f;
            for (uint32_t i = tid; i < H; i += kMegaThreads) {
                const float v = bf16_to_f32(a.input[i]);
                sum += v * v;
            }
            sum = wave_sum_f32(sum);
            if (lane == 0u) s_wsum[wave] = sum;
            __syncthreads();
            float total = 0.0f;
#pragma unroll
            for (uint32_t ww = 0u; ww < 8u; ++ww) total += s_wsum[ww];
            const float inv = rsqrtf(total / static_cast<float>(H) + eps);
            const bf16_t* nw = p_norm(l0.params[HunyuanInputNorm]);
            const uint32_t head = blk * kHGroupsPerCta + wave;
            const uint32_t col = head * 128u + lane * 4u;
            const uint2 xr = *reinterpret_cast<const uint2*>(a.input + col);
            const uint2 wr = *reinterpret_cast<const uint2*>(nw + col);
            auto nm = [&](uint16_t xb, uint16_t wb) {
                return rounded(rounded(bf16_bits_to_f32(xb) * inv) * bf16_bits_to_f32(wb));
            };
            rotate_raw(w_suh(l0.weights[proj]), w.codes[proj], w.scales[proj], head,
                       {nm(xr.x & 0xFFFFu, wr.x & 0xFFFFu), nm(xr.x >> 16u, wr.x >> 16u),
                        nm(xr.y & 0xFFFFu, wr.y & 0xFFFFu), nm(xr.y >> 16u, wr.y >> 16u)});
        }
        mega_grid_barrier(w, grid_size, ++epoch);
    }

    const bf16_t* cur_in = vector_live(a.input);
    for (uint32_t layer = 0u; layer < layer_count; ++layer) {
        const auto& l = a.layers[layer];
        const uint16_t wq = l.weights[HunyuanQ], wk = l.weights[HunyuanK], wv = l.weights[HunyuanV];
        const uint16_t wo = l.weights[HunyuanO];
        const uint16_t wg = l.weights[HunyuanGate], wu = l.weights[HunyuanUp], wd = l.weights[HunyuanDown];

#pragma nounroll
        for (uint32_t stage = 0u; stage < 4u; ++stage) {
            const uint32_t proj_count = (stage == 0u) ? 3u : ((stage == 2u) ? 2u : 1u);
            const uint32_t first_proj = (stage == 0u) ? 0u : ((stage == 1u) ? 3u : ((stage == 2u) ? 4u : 6u));
            const uint32_t k_dim = (stage == 3u) ? F : H;
            const uint32_t k_groups = (stage == 3u) ? kFGroups : kHGroups;
            const uint32_t splits = (stage == 0u) ? qkv_splits : ((stage == 1u) ? o_splits : ((stage == 2u) ? gu_splits : down_splits));
            const uint32_t gps = (k_groups + splits - 1u) / splits;

            uint32_t task_base = 0u;
            uint32_t accum_base = 0u;
#pragma nounroll
            for (uint32_t p = 0u; p < proj_count; ++p) {
                const uint32_t pid = first_proj + p;
                const uint32_t n_dim = (pid == HunyuanK || pid == HunyuanV) ? kKv
                                       : ((pid == HunyuanGate || pid == HunyuanUp) ? F : H);
                const uint32_t n_blocks = n_dim >> 7u;  // 128 cols per WG=256 block (WAVES=8)
                const uint32_t p_tasks = n_blocks * splits;
                const uint32_t task_end = task_base + p_tasks;
                const uint32_t* trellis = w_trellis(l.weights[pid]);
                for (uint32_t task = b; task < task_end; task += grid_size) {
                    if (task >= task_base) {
                        const uint32_t lt = task - task_base;
                        gemv_exl3_4bit_m1<8u>(
                            w.codes[p], w.scales[p], trellis, w.accum + accum_base,
                            n_dim, k_dim, gps, lt % n_blocks, lt / n_blocks);
                    }
                }
                task_base = task_end;
                accum_base += n_dim * splits;
            }
            mega_grid_barrier(w, grid_size, ++epoch);

            if (stage == 0u) {
                // Unified Attention:
                // - pos < 32: single-pass (active_splits=1, 16 blocks) directly writes O codes,
                //   saving 1 full-GPU grid barrier and 112 redundant Q-restore/RoPE blocks per layer.
                // - pos >= 32: split-K across long_split_k blocks with zero intermediate barrier.
                const uint32_t total_pages = pos / page_tokens + 1u;
                const uint32_t last_logical = total_pages - 1u;
                const uint32_t active_splits = (pos < 32u) ? 1u : long_split_k;
                for (uint32_t task = b; task < kQHeads * active_splits; task += grid_size) {
                    const uint32_t h = task % kQHeads;
                    const uint32_t sp = task / kQHeads;
                    const uint32_t kh = h >> 2u;
                    if (sp >= total_pages) {
                        if (tid == 0u) {
                            w.attn_partials[task].maximum = -FLT_MAX;
                            w.attn_partials[task].denominator = 0.0f;
                        }
                        continue;
                    }
                    if (wave == 0u) {
                        *reinterpret_cast<float4*>(smem.attn.q + lane * 4u) =
                            restore_raw(w.accum, w_svh(wq), H, qkv_splits, h);
                    } else if (sp == 0u && wave == 1u) {
                        *reinterpret_cast<float4*>(smem.attn.k + lane * 4u) =
                            restore_raw(w.accum + H * qkv_splits, w_svh(wk), kKv, qkv_splits, kh);
                    } else if (sp == 0u && wave == 2u) {
                        *reinterpret_cast<float4*>(smem.attn.v + lane * 4u) =
                            restore_raw(w.accum + (H + kKv) * qkv_splits, w_svh(wv), kKv, qkv_splits, kh);
                    } else if (wave == 3u) {
                        const float a0 = static_cast<float>(pos) * static_cast<float>(inv_freq[lane]);
                        const float a1 = static_cast<float>(pos) * static_cast<float>(inv_freq[lane + 32u]);
                        smem.attn.cs[lane] = rounded(cosf(a0));
                        smem.attn.sn[lane] = rounded(sinf(a0));
                        smem.attn.cs[lane + 32u] = rounded(cosf(a1));
                        smem.attn.sn[lane + 32u] = rounded(sinf(a1));
                    }
                    __syncthreads();
                    const bool active = sp == 0u || tid < 128u;
                    const uint32_t is_k = tid >> 7u;
                    const uint32_t d = tid & 127u;
                    float* vec = is_k ? smem.attn.k : smem.attn.q;
                    float rot = 0.0f;
                    if (active) {
                        const float lhs = rounded(vec[d] * smem.attn.cs[d & 63u]);
                        const float rhs = rounded(vec[d ^ 64u] * smem.attn.sn[d & 63u]);
                        rot = rounded(d < 64u ? (lhs - rhs) : (lhs + rhs));
                        const float wsq = wave_sum_f32(rot * rot);
                        if (lane == 0u) s_wsum[wave] = wsq;
                    }
                    __syncthreads();
                    if (active) {
                        const float inv = rsqrtf(
                            ((is_k ? (s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7])
                                   : (s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3])) / 128.0f) + eps);
                        const bf16_t* nw = p_norm(l.params[is_k ? HunyuanKNorm : HunyuanQNorm]);
                        vec[d] = rounded(rounded(rot * inv) * bf16_to_f32(nw[d]));
                    }
                    __syncthreads();

                    if (sp == 0u) {
                        if constexpr (!FP8_KV) {
                            if ((h & 3u) == 0u && tid < 128u) {
                                const size_t dst = static_cast<size_t>(layer) * a.kv_bf16.elems_per_layer +
                                                   static_cast<size_t>(last_page) * a.kv_bf16.elems_per_page +
                                                   static_cast<size_t>(pos % page_tokens) * a.kv_bf16.elems_per_token +
                                                   kh * 128u + tid;
                                a.kv_bf16.k_pool[dst].data = f32_to_bf16_rne_device(smem.attn.k[tid]);
                                a.kv_bf16.v_pool[dst].data = f32_to_bf16_rne_device(smem.attn.v[tid]);
                            }
                        } else {
                            if (wave == 0u) {
                                const float4 kv4 = *reinterpret_cast<const float4*>(smem.attn.k + lane * 4u);
                                const float4 vv4 = *reinterpret_cast<const float4*>(smem.attn.v + lane * 4u);
                                const float kpeak = wave_max_f32(fmaxf(fmaxf(fabsf(kv4.x), fabsf(kv4.y)),
                                                                       fmaxf(fabsf(kv4.z), fabsf(kv4.w))));
                                const float vpeak = wave_max_f32(fmaxf(fmaxf(fabsf(vv4.x), fabsf(vv4.y)),
                                                                       fmaxf(fabsf(vv4.z), fabsf(vv4.w))));
                                constexpr float kMinFp8ScalePeak = kFp8Max * 1.17549435e-38f;
                                const float cur_ks = (kpeak < kMinFp8ScalePeak) ? 1.0f : (kpeak * kInvFp8Max);
                                const float cur_vs = (vpeak < kMinFp8ScalePeak) ? 1.0f : (vpeak * kInvFp8Max);
                                const float inv_ks = (kpeak < kMinFp8ScalePeak) ? 1.0f : (kFp8Max * mega_fast_rcp(kpeak));
                                const float inv_vs = (vpeak < kMinFp8ScalePeak) ? 1.0f : (kFp8Max * mega_fast_rcp(vpeak));
                                const uint32_t kq4 = mega_fp8_encode_x4(
                                    kv4.x * inv_ks, kv4.y * inv_ks, kv4.z * inv_ks, kv4.w * inv_ks);
                                const uint32_t vq4 = mega_fp8_encode_x4(
                                    vv4.x * inv_vs, vv4.y * inv_vs, vv4.z * inv_vs, vv4.w * inv_vs);
                                const float4 dk = mega_fp8_decode_x4(kq4);
                                const float4 dv = mega_fp8_decode_x4(vq4);
                                *reinterpret_cast<float4*>(smem.attn.k + lane * 4u) =
                                    make_float4(dk.x * cur_ks, dk.y * cur_ks, dk.z * cur_ks, dk.w * cur_ks);
                                *reinterpret_cast<float4*>(smem.attn.v + lane * 4u) =
                                    make_float4(dv.x * cur_vs, dv.y * cur_vs, dv.z * cur_vs, dv.w * cur_vs);
                                if ((h & 3u) == 0u) {
                                    const size_t dst = static_cast<size_t>(layer) * a.kv_fp8.elems_per_layer +
                                                       static_cast<size_t>(last_page) * a.kv_fp8.elems_per_page +
                                                       static_cast<size_t>(pos % page_tokens) * a.kv_fp8.elems_per_token +
                                                       kh * 128u + lane * 4u;
                                    *reinterpret_cast<uint32_t*>(a.kv_fp8.k_pool + dst) = kq4;
                                    *reinterpret_cast<uint32_t*>(a.kv_fp8.v_pool + dst) = vq4;
                                    if (lane == 0u) {
                                        const size_t si = (static_cast<size_t>(layer) * num_pages * page_tokens +
                                            static_cast<size_t>(last_page) * page_tokens + (pos % page_tokens)) * kKvHeads + kh;
                                        a.kv_fp8.k_scale_pool[si] = cur_ks;
                                        a.kv_fp8.v_scale_pool[si] = cur_vs;
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    }

                    float4 qr = *reinterpret_cast<const float4*>(smem.attn.q + lane * 4u);
                    if constexpr (FP8_KV) {
                        const float sl = scale * kLog2E;
                        qr.x *= sl; qr.y *= sl; qr.z *= sl; qr.w *= sl;
                    }
                    float sum = 0.0f, mx = -FLT_MAX;
                    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                    for (int32_t logical_i = static_cast<int32_t>(last_logical - sp);
                         logical_i >= 0;
                         logical_i -= static_cast<int32_t>(active_splits)) {
                        const uint32_t logical = static_cast<uint32_t>(logical_i);
                        const uint32_t page = table[logical];
                        if (page >= num_pages) {
                            // 一部の CTA だけがグリッド同期を抜けないようにする。
                            if (tid == 0u) atomicOr(error_word, 1u);
                            break;
                        }
                        const uint32_t start = logical * page_tokens;
                        const uint32_t lim = min(page_tokens, pos - start + 1u);
                        if constexpr (!FP8_KV) {
                            const size_t pbase = static_cast<size_t>(layer) * a.kv_bf16.elems_per_layer +
                                                 static_cast<size_t>(page) * a.kv_bf16.elems_per_page +
                                                 kh * 128u + lane * 4u;
                            for (uint32_t off = wave; off < lim; off += 8u) {
                                float k0, k1, k2, k3, v0, v1, v2, v3;
                                if (start + off == pos) {
                                    const float4 kv4 = *reinterpret_cast<const float4*>(smem.attn.k + lane * 4u);
                                    const float4 vv4 = *reinterpret_cast<const float4*>(smem.attn.v + lane * 4u);
                                    k0 = kv4.x; k1 = kv4.y; k2 = kv4.z; k3 = kv4.w;
                                    v0 = vv4.x; v1 = vv4.y; v2 = vv4.z; v3 = vv4.w;
                                } else {
                                    const size_t idx = pbase + static_cast<size_t>(off) * a.kv_bf16.elems_per_token;
                                    const uint2 kr = *reinterpret_cast<const uint2*>(a.kv_bf16.k_pool + idx);
                                    const uint2 vr = *reinterpret_cast<const uint2*>(a.kv_bf16.v_pool + idx);
                                    k0 = bf16_bits_to_f32(kr.x & 0xFFFFu); k1 = bf16_bits_to_f32(kr.x >> 16u);
                                    k2 = bf16_bits_to_f32(kr.y & 0xFFFFu); k3 = bf16_bits_to_f32(kr.y >> 16u);
                                    v0 = bf16_bits_to_f32(vr.x & 0xFFFFu); v1 = bf16_bits_to_f32(vr.x >> 16u);
                                    v2 = bf16_bits_to_f32(vr.y & 0xFFFFu); v3 = bf16_bits_to_f32(vr.y >> 16u);
                                }
                                const float dot = qr.x * k0 + qr.y * k1 + qr.z * k2 + qr.w * k3;
                                const float score = wave_sum_f32(dot) * scale;
                                const float next = fmaxf(mx, score);
                                const float alpha = __expf(mx - next);
                                const float wt = __expf(score - next);
                                sum = sum * alpha + wt;
                                mx = next;
                                acc0 = acc0 * alpha + wt * v0;
                                acc1 = acc1 * alpha + wt * v1;
                                acc2 = acc2 * alpha + wt * v2;
                                acc3 = acc3 * alpha + wt * v3;
                            }
                        } else {
                            const size_t pbase = static_cast<size_t>(layer) * a.kv_fp8.elems_per_layer +
                                                 static_cast<size_t>(page) * a.kv_fp8.elems_per_page +
                                                 kh * 128u + lane * 4u;
                            const size_t scale_layer = static_cast<size_t>(layer) * num_pages * page_tokens * kKvHeads;
                            for (uint32_t off = wave; off < lim; off += 8u) {
                                float k0, k1, k2, k3, v0, v1, v2, v3, ks_tok, vs_tok;
                                if (start + off == pos) {
                                    const float4 kv4 = *reinterpret_cast<const float4*>(smem.attn.k + lane * 4u);
                                    const float4 vv4 = *reinterpret_cast<const float4*>(smem.attn.v + lane * 4u);
                                    k0 = kv4.x; k1 = kv4.y; k2 = kv4.z; k3 = kv4.w;
                                    v0 = vv4.x; v1 = vv4.y; v2 = vv4.z; v3 = vv4.w;
                                    ks_tok = 1.0f; vs_tok = 1.0f;
                                } else {
                                    const size_t idx = pbase + static_cast<size_t>(off) * a.kv_fp8.elems_per_token;
                                    const uint32_t k4 = *reinterpret_cast<const uint32_t*>(a.kv_fp8.k_pool + idx);
                                    const uint32_t v4 = *reinterpret_cast<const uint32_t*>(a.kv_fp8.v_pool + idx);
                                    const size_t si = scale_layer + (static_cast<size_t>(page) * page_tokens + off) * kKvHeads + kh;
                                    ks_tok = a.kv_fp8.k_scale_pool[si];
                                    vs_tok = a.kv_fp8.v_scale_pool[si];
                                    const float4 kf = mega_fp8_decode_x4(k4);
                                    const float4 vf = mega_fp8_decode_x4(v4);
                                    k0 = kf.x; k1 = kf.y; k2 = kf.z; k3 = kf.w;
                                    v0 = vf.x; v1 = vf.y; v2 = vf.z; v3 = vf.w;
                                }
                                const float dot = qr.x * k0 + qr.y * k1 + qr.z * k2 + qr.w * k3;
                                const float score = wave_sum_f32(dot) * ks_tok;
                                const float next = fmaxf(mx, score);
                                const float alpha = mega_fast_exp2(mx - next);
                                const float wt = mega_fast_exp2(score - next);
                                const float vw = wt * vs_tok;
                                sum = fmaf(sum, alpha, wt);
                                mx = next;
                                acc0 = fmaf(vw, v0, acc0 * alpha);
                                acc1 = fmaf(vw, v1, acc1 * alpha);
                                acc2 = fmaf(vw, v2, acc2 * alpha);
                                acc3 = fmaf(vw, v3, acc3 * alpha);
                            }
                        }
                    }
                    if (lane == 0u) { smem.attn.sums[wave] = sum; smem.attn.maxima[wave] = mx; }
                    *reinterpret_cast<float4*>(smem.attn.acc[wave] + lane * 4u) = {acc0, acc1, acc2, acc3};
                    __syncthreads();
                    if (wave == 0u) {
                        float m = -FLT_MAX;
#pragma unroll
                        for (uint32_t ww = 0u; ww < 8u; ++ww)
                            if (smem.attn.sums[ww] > 0.0f) m = fmaxf(m, smem.attn.maxima[ww]);
                        float4 r{};
                        float denom = 0.0f;
#pragma unroll
                        for (uint32_t ww = 0u; ww < 8u; ++ww) {
                            const float wt = smem.attn.sums[ww] > 0.0f
                                ? (FP8_KV ? mega_fast_exp2(smem.attn.maxima[ww] - m) : __expf(smem.attn.maxima[ww] - m))
                                : 0.0f;
                            denom += smem.attn.sums[ww] * wt;
                            const float4 av = *reinterpret_cast<const float4*>(smem.attn.acc[ww] + lane * 4u);
                            r.x += av.x * wt; r.y += av.y * wt; r.z += av.z * wt; r.w += av.w * wt;
                        }
                        if (active_splits == 1u) {
                            const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
                            rotate_raw(w_suh(wo), w.codes[0], w.scales[0], h,
                                       {rounded(r.x * inv_d), rounded(r.y * inv_d),
                                        rounded(r.z * inv_d), rounded(r.w * inv_d)});
                        } else {
                            w.attn_partials[task].values[lane] = r;
                            if (lane == 0u) {
                                w.attn_partials[task].maximum = m;
                                w.attn_partials[task].denominator = denom;
                            }
                        }
                    }
                    __syncthreads();
                }
                mega_grid_barrier(w, grid_size, ++epoch);

                if (active_splits > 1u) {
                    if (b < kQHeads && wave == 0u) {
                        float m = -FLT_MAX;
                        for (uint32_t sp = 0u; sp < active_splits; ++sp) {
                            const uint32_t idx = sp * kQHeads + b;
                            if (w.attn_partials[idx].denominator > 0.0f) m = fmaxf(m, w.attn_partials[idx].maximum);
                        }
                        float4 r{};
                        float denom = 0.0f;
                        for (uint32_t sp = 0u; sp < active_splits; ++sp) {
                            const uint32_t idx = sp * kQHeads + b;
                            const float sd = w.attn_partials[idx].denominator;
                            if (sd <= 0.0f) continue;
                            const float wt = FP8_KV ? mega_fast_exp2(w.attn_partials[idx].maximum - m)
                                                    : __expf(w.attn_partials[idx].maximum - m);
                            denom += sd * wt;
                            const float4 av = w.attn_partials[idx].values[lane];
                            r.x += av.x * wt; r.y += av.y * wt; r.z += av.z * wt; r.w += av.w * wt;
                        }
                        const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
                        rotate_raw(w_suh(wo), w.codes[0], w.scales[0], b,
                                   {rounded(r.x * inv_d), rounded(r.y * inv_d),
                                    rounded(r.z * inv_d), rounded(r.w * inv_d)});
                    }
                    mega_grid_barrier(w, grid_size, ++epoch);
                }
            } else if (stage == 1u) {
                // Fused O-Restore + ResidualAdd + PostNorm + Gate/Up Rotate_in
                if (b < 2u * kHNormCtasPerProj) {
                    const uint32_t proj = b / kHNormCtasPerProj;
                    const uint32_t blk = b % kHNormCtasPerProj;
                    const uint16_t* o_svh = w_svh(wo);
                    float sum = 0.0f;
                    for (uint32_t g = wave; g < kHGroups; g += 8u) {
                        const float4 ov = restore_raw(w.accum, o_svh, H, o_splits, g);
                        const uint32_t col = g * 128u + lane * 4u;
                        const uint2 xr = *reinterpret_cast<const uint2*>(cur_in + col);
                        const uint16_t r0 = f32_to_bf16_rne_device(ov.x + bf16_bits_to_f32(xr.x & 0xFFFFu));
                        const uint16_t r1 = f32_to_bf16_rne_device(ov.y + bf16_bits_to_f32(xr.x >> 16u));
                        const uint16_t r2 = f32_to_bf16_rne_device(ov.z + bf16_bits_to_f32(xr.y & 0xFFFFu));
                        const uint16_t r3 = f32_to_bf16_rne_device(ov.w + bf16_bits_to_f32(xr.y >> 16u));
                        const uint2 pk = make_uint2(
                            static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16u),
                            static_cast<uint32_t>(r2) | (static_cast<uint32_t>(r3) << 16u));
                        if (b == 0u) *reinterpret_cast<uint2*>(w.residual + col) = pk;
                        *reinterpret_cast<uint2*>(smem.res + col) = pk;
                        const float f0 = bf16_bits_to_f32(r0), f1 = bf16_bits_to_f32(r1);
                        const float f2 = bf16_bits_to_f32(r2), f3 = bf16_bits_to_f32(r3);
                        sum += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
                    }
                    sum = wave_sum_f32(sum);
                    if (lane == 0u) s_wsum[wave] = sum;
                    __syncthreads();
                    float total = 0.0f;
#pragma unroll
                    for (uint32_t ww = 0u; ww < 8u; ++ww) total += s_wsum[ww];
                    const float inv = rsqrtf(total / static_cast<float>(H) + eps);
                    const bf16_t* pnw = p_norm(l.params[HunyuanPostNorm]);
                    const uint32_t head = blk * kHGroupsPerCta + wave;
                    const uint32_t col = head * 128u + lane * 4u;
                    const uint2 rv = *reinterpret_cast<const uint2*>(smem.res + col);
                    const uint2 wr = *reinterpret_cast<const uint2*>(pnw + col);
                    auto nm = [&](uint16_t xb, uint16_t wb) {
                        return rounded(rounded(bf16_bits_to_f32(xb) * inv) * bf16_bits_to_f32(wb));
                    };
                    rotate_raw(w_suh(proj == 0u ? wg : wu), w.codes[proj], w.scales[proj], head,
                               {nm(rv.x & 0xFFFFu, wr.x & 0xFFFFu), nm(rv.x >> 16u, wr.x >> 16u),
                                nm(rv.y & 0xFFFFu, wr.y & 0xFFFFu), nm(rv.y >> 16u, wr.y >> 16u)});
                }
                mega_grid_barrier(w, grid_size, ++epoch);
            } else if (stage == 2u) {
                // Fused Gate+Up Restore + SwiGLU + Down Rotate_in
                const uint32_t g = b * 8u + wave;
                if (g < kFGroups) {
                    const float4 gv = restore_raw(w.accum, w_svh(wg), F, gu_splits, g);
                    const float4 uv = restore_raw(w.accum + F * gu_splits, w_svh(wu), F, gu_splits, g);
                    auto prod = [](float gx, float ux) {
                        return rounded(ux * rounded(gx / (1.0f + __expf(-gx))));
                    };
                    rotate_raw(w_suh(wd), w.codes[0], w.scales[0], g,
                               {prod(gv.x, uv.x), prod(gv.y, uv.y), prod(gv.z, uv.z), prod(gv.w, uv.w)});
                }
                mega_grid_barrier(w, grid_size, ++epoch);
            } else {
                // Fused Down-Restore + ResidualAdd + Next-Layer InputNorm + Next-Layer QKV Rotate_in
                if (layer + 1u == layer_count) {
                    const uint32_t g = b * 8u + wave;
                    if (g < kHGroups) {
                        const float4 dv = restore_raw(w.accum, w_svh(wd), H, down_splits, g);
                        const uint32_t col = g * 128u + lane * 4u;
                        const uint2 rr = *reinterpret_cast<const uint2*>(w.residual + col);
                        const uint16_t o0 = f32_to_bf16_rne_device(dv.x + bf16_bits_to_f32(rr.x & 0xFFFFu));
                        const uint16_t o1 = f32_to_bf16_rne_device(dv.y + bf16_bits_to_f32(rr.x >> 16u));
                        const uint16_t o2 = f32_to_bf16_rne_device(dv.z + bf16_bits_to_f32(rr.y & 0xFFFFu));
                        const uint16_t o3 = f32_to_bf16_rne_device(dv.w + bf16_bits_to_f32(rr.y >> 16u));
                        *reinterpret_cast<uint2*>(a.output + col) = make_uint2(
                            static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16u),
                            static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16u));
                    }
                } else {
                    const auto& next_l = a.layers[layer + 1u];
                    if (b < 3u * kHNormCtasPerProj) {
                        const uint32_t proj = b / kHNormCtasPerProj;
                        const uint32_t blk = b % kHNormCtasPerProj;
                        const uint16_t* d_svh = w_svh(wd);
                        float sum = 0.0f;
                        for (uint32_t g = wave; g < kHGroups; g += 8u) {
                            const float4 dv = restore_raw(w.accum, d_svh, H, down_splits, g);
                            const uint32_t col = g * 128u + lane * 4u;
                            const uint2 rr = *reinterpret_cast<const uint2*>(w.residual + col);
                            const uint16_t h0 = f32_to_bf16_rne_device(dv.x + bf16_bits_to_f32(rr.x & 0xFFFFu));
                            const uint16_t h1 = f32_to_bf16_rne_device(dv.y + bf16_bits_to_f32(rr.x >> 16u));
                            const uint16_t h2 = f32_to_bf16_rne_device(dv.z + bf16_bits_to_f32(rr.y & 0xFFFFu));
                            const uint16_t h3 = f32_to_bf16_rne_device(dv.w + bf16_bits_to_f32(rr.y >> 16u));
                            const uint2 pk = make_uint2(
                                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16u),
                                static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16u));
                            if (b == 0u) *reinterpret_cast<uint2*>(w.hidden + col) = pk;
                            *reinterpret_cast<uint2*>(smem.res + col) = pk;
                            const float f0 = bf16_bits_to_f32(h0), f1 = bf16_bits_to_f32(h1);
                            const float f2 = bf16_bits_to_f32(h2), f3 = bf16_bits_to_f32(h3);
                            sum += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
                        }
                        sum = wave_sum_f32(sum);
                        if (lane == 0u) s_wsum[wave] = sum;
                        __syncthreads();
                        float total = 0.0f;
#pragma unroll
                        for (uint32_t ww = 0u; ww < 8u; ++ww) total += s_wsum[ww];
                        const float inv = rsqrtf(total / static_cast<float>(H) + eps);
                        const bf16_t* inw = p_norm(next_l.params[HunyuanInputNorm]);
                        const uint32_t head = blk * kHGroupsPerCta + wave;
                        const uint32_t col = head * 128u + lane * 4u;
                        const uint2 hv = *reinterpret_cast<const uint2*>(smem.res + col);
                        const uint2 wr = *reinterpret_cast<const uint2*>(inw + col);
                        auto nm = [&](uint16_t xb, uint16_t wb) {
                            return rounded(rounded(bf16_bits_to_f32(xb) * inv) * bf16_bits_to_f32(wb));
                        };
                        rotate_raw(w_suh(next_l.weights[proj]), w.codes[proj], w.scales[proj], head,
                                   {nm(hv.x & 0xFFFFu, wr.x & 0xFFFFu), nm(hv.x >> 16u, wr.x >> 16u),
                                    nm(hv.y & 0xFFFFu, wr.y & 0xFFFFu), nm(hv.y >> 16u, wr.y >> 16u)});
                    }
                    cur_in = w.hidden;
                    mega_grid_barrier(w, grid_size, ++epoch);
                }
            }
        }
    }
}

template <uint32_t H, uint32_t F, bool FP8_KV>
uint32_t probe_mega_grid_size() {
    static std::atomic<int> cached[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return 0u;
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev > 0 ? static_cast<uint32_t>(prev) : 0u;
    hipDeviceProp_t prop{};
    int blocks = 0;
    uint32_t grid = 0u;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        prop.cooperativeLaunch && prop.warpSize == 32 && prop.maxThreadsPerBlock >= int(kMegaThreads) &&
        ::shelf::gpu::is_rdna4_arch_name(prop.gcnArchName) &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, hunyuan_persistent_decode_kernel<H, F, FP8_KV>, kMegaThreads, 0) == hipSuccess &&
        blocks > 0 && prop.multiProcessorCount > 0) {
        const uint32_t candidates[] = {128u, 96u, 64u, 48u, 32u};
        for (uint32_t c : candidates) {
            if (c >= 96u && !::shelf::gpu::supports_128_cta_megakernel(prop)) continue;
            if (::shelf::gpu::cooperative_grid_fits(prop, blocks, c)) {
                grid = c;
                break;
            }
        }
    }
    cached[dev].store(grid > 0u ? static_cast<int>(grid) : -1, std::memory_order_release);
    return grid;
}


using hymt_i32x2_t = int32_t __attribute__((ext_vector_type(2)));
using hymt_i32x8_t = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ hymt_i32x8_t hymt_wmma_i32_16x16x16_i8(
    hymt_i32x2_t a, hymt_i32x2_t b, hymt_i32x8_t c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__host__ __device__ __forceinline__ size_t align256_size(size_t n) {
    return (n + 255u) & ~size_t{255u};
}

__host__ __device__ __forceinline__ void verify_stage_splits(
    uint32_t rows, uint32_t grid_size, uint32_t mt,
    uint32_t& qkv_splits, uint32_t& o_splits, uint32_t& gu_splits, uint32_t& down_splits) {
    const uint32_t rb = (rows + 16u * mt - 1u) / (16u * mt);
    const bool wide = (grid_size >= 128u);
    qkv_splits = (rb == 1u) ? 4u : ((rb == 2u) ? 2u : 1u);
    o_splits = (rb == 1u) ? (wide ? 8u : 4u)
                          : ((rb == 2u) ? (wide ? 4u : 2u) : (wide ? 2u : 1u));
    gu_splits = 1u;
    down_splits = (rb == 1u) ? (wide ? 8u : 4u)
                             : ((rb == 2u) ? (wide ? 4u : 2u) : (wide ? 2u : 1u));
}

struct HunyuanVerifyWorkspaceView {
    uint32_t* arrival;
    uint32_t* epoch;
    bf16_t* hidden;
    bf16_t* residual;
    int8_t* codes;
    float* scales;
    HunyuanMegaWorkspace::Partial* attn_partials;
    float* accum;
    size_t total_bytes;
};

__host__ __device__ __forceinline__ HunyuanVerifyWorkspaceView make_verify_workspace_view(
    void* base, uint32_t h, uint32_t f, uint32_t rows, uint32_t grid_size, uint32_t mt) {
    HunyuanVerifyWorkspaceView v{};
    auto* ptr = static_cast<uint8_t*>(base);
    size_t off = 0u;
    v.arrival = reinterpret_cast<uint32_t*>(ptr + off);
    v.epoch = reinterpret_cast<uint32_t*>(ptr + off + 128u);
    off += 256u;
    v.hidden = reinterpret_cast<bf16_t*>(ptr + off);
    off += align256_size(static_cast<size_t>(rows) * h * sizeof(bf16_t));
    v.residual = reinterpret_cast<bf16_t*>(ptr + off);
    off += align256_size(static_cast<size_t>(rows) * h * sizeof(bf16_t));
    const size_t codes_row = (3u * h > f) ? (3u * h) : f;
    v.codes = reinterpret_cast<int8_t*>(ptr + off);
    off += align256_size(static_cast<size_t>(rows) * codes_row);
    const size_t scales_row = (3u * (h >> 7u) > (f >> 7u)) ? (3u * (h >> 7u)) : (f >> 7u);
    v.scales = reinterpret_cast<float*>(ptr + off);
    off += align256_size(static_cast<size_t>(rows) * scales_row * sizeof(float));
    v.attn_partials = reinterpret_cast<HunyuanMegaWorkspace::Partial*>(ptr + off);
    off += align256_size(128u * sizeof(HunyuanMegaWorkspace::Partial));
    uint32_t qkv_sp = 1u, o_sp = 1u, gu_sp = 1u, down_sp = 1u;
    verify_stage_splits(rows, grid_size, mt, qkv_sp, o_sp, gu_sp, down_sp);
    const uint32_t kv = h >> 2u;
    size_t max_accum = static_cast<size_t>(rows) * (h + 2u * kv) * qkv_sp;
    const size_t o_accum = static_cast<size_t>(rows) * h * o_sp;
    const size_t gu_accum = static_cast<size_t>(rows) * (2u * f) * gu_sp;
    const size_t d_accum = static_cast<size_t>(rows) * h * down_sp;
    if (o_accum > max_accum) max_accum = o_accum;
    if (gu_accum > max_accum) max_accum = gu_accum;
    if (d_accum > max_accum) max_accum = d_accum;
    v.accum = reinterpret_cast<float*>(ptr + off);
    off += align256_size(max_accum * sizeof(float));
    v.total_bytes = off;
    return v;
}

__device__ __forceinline__ void mega_grid_barrier_raw(
    uint32_t* arrival, uint32_t* epoch_ptr, uint32_t grid_size, uint32_t epoch) {
    auto* g_arr = as_global_ptr(arrival);
    auto* g_ep = as_global_ptr(epoch_ptr);
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t old = __scoped_atomic_fetch_add(
            g_arr, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (old == epoch * grid_size - 1u) {
            __scoped_atomic_store_n(g_ep, epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(g_ep, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < epoch)
                __builtin_amdgcn_s_sleep(1);
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

__device__ __forceinline__ float4 restore_raw_row(
    const float* yprime, const uint16_t* svh,
    uint32_t rows, uint32_t n, uint32_t splits, uint32_t row, uint32_t head) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = head * 128u + lane * 4u;
    float4 v{};
    for (uint32_t z = 0u; z < splits; ++z) {
        const float4 t = *reinterpret_cast<const float4*>(
            yprime + (static_cast<size_t>(z) * rows + row) * n + col);
        v.x += t.x;
        v.y += t.y;
        v.z += t.z;
        v.w += t.w;
    }
    exl3_detail::fwht128(v.x, v.y, v.z, v.w, lane);
    v.x = rounded((v.x * kInvSqrt128) * f16_bits_to_f32(svh[col]));
    v.y = rounded((v.y * kInvSqrt128) * f16_bits_to_f32(svh[col + 1u]));
    v.z = rounded((v.z * kInvSqrt128) * f16_bits_to_f32(svh[col + 2u]));
    v.w = rounded((v.w * kInvSqrt128) * f16_bits_to_f32(svh[col + 3u]));
    return v;
}

__device__ __forceinline__ void rotate_raw_row(
    const uint16_t* suh, int8_t* codes, float* scales,
    uint32_t row, uint32_t k, uint32_t head, float4 v) {
    rotate_raw(
        suh,
        codes + static_cast<size_t>(row) * k,
        scales + static_cast<size_t>(row) * (k >> 7u),
        head, v);
}

template <uint32_t WAVES, uint32_t MT>
__device__ __forceinline__ void gemm_exl3_4bit_wmma(
    const int8_t* __restrict__ codes_in,
    const float* __restrict__ scales_in,
    const uint32_t* __restrict__ trellis_in,
    float* __restrict__ yprime_in,
    uint32_t rows,
    uint32_t n,
    uint32_t k,
    uint32_t groups_per_split,
    uint32_t rb,
    uint32_t tile_x,
    uint32_t tile_z) {
    const auto* __restrict__ codes = as_global_ptr(readfirstlane_ptr(codes_in));
    const auto* __restrict__ scales = as_global_ptr(readfirstlane_ptr(scales_in));
    const auto* __restrict__ trellis = as_global_ptr(readfirstlane_ptr(trellis_in));
    auto* __restrict__ yprime = as_global_ptr(readfirstlane_ptr(yprime_in));
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t nt = __builtin_amdgcn_readfirstlane(tile_x * WAVES + wave);
    const uint32_t n0 = nt * 16u;
    const uint32_t m0 = __builtin_amdgcn_readfirstlane(rb * (16u * MT));
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4u;

    const uint32_t g0 = __builtin_amdgcn_readfirstlane(tile_z * groups_per_split);
    const uint32_t g1 = __builtin_amdgcn_readfirstlane(min(k >> 7u, g0 + groups_per_split));
    auto* __restrict__ yslice = yprime + static_cast<size_t>(tile_z) * rows * n;
    if (g0 >= g1) {
#pragma unroll
        for (uint32_t mt = 0u; mt < MT; ++mt) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t m = m0 + mt * 16u + half * 8u + i;
                if (m < rows) yslice[static_cast<size_t>(m) * n + n0 + col] = 0.0f;
            }
        }
        return;
    }

    const int8_t __attribute__((address_space(1)))* arow[MT];
    uint32_t arow_ok[MT];
#pragma unroll
    for (uint32_t mt = 0u; mt < MT; ++mt) {
        const uint32_t m = m0 + mt * 16u + col;
        arow_ok[mt] = m < rows ? 1u : 0u;
        arow[mt] = codes + static_cast<size_t>(arow_ok[mt] ? m : 0u) * k + half * 8u;
    }

    float accf[MT][8];
#pragma unroll
    for (uint32_t mt = 0u; mt < MT; ++mt) {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) accf[mt][i] = 0.0f;
    }

    uint32_t bias_c = 0x80C0u;
    asm("" : "+v"(bias_c));

    const auto* tile_base = trellis + static_cast<size_t>(nt) * (k >> 4u) * 32u;
    const auto* wp1 = tile_base + static_cast<size_t>(g0 * 8u) * 32u + lane;
    uint32_t cur[4];
    uint32_t nxt[4];
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        cur[s] = wp1[s * 32u];
    }

    const uint32_t k_groups = k >> 7u;
    for (uint32_t g = g0; g < g1; ++g) {
        hymt_i32x8_t acc[MT];
#pragma unroll
        for (uint32_t mt = 0u; mt < MT; ++mt) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) acc[mt][i] = 0;
        }
#pragma clang loop unroll(disable)
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            if (kh == 0u || g + 1u < g1) {
                wp1 += 128u;
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    nxt[s] = wp1[s * 32u];
                }
            }
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t w1 = cur[s];
                const uint32_t w0 = static_cast<uint32_t>(
                    __shfl(static_cast<int>(w1), static_cast<int>((lane + 31u) & 31u)));
                const uint32_t u_hi = __builtin_amdgcn_alignbit(w0, w1, 20u);
                hymt_i32x2_t b;
                b[0] = fast_pack4_b3_signed(
                    __builtin_amdgcn_ubfe(u_hi, 8u, 16u),
                    __builtin_amdgcn_ubfe(u_hi, 4u, 16u),
                    u_hi & 0xFFFFu,
                    w1 >> 16u, bias_c);
                b[1] = fast_pack4_b3_signed(
                    __builtin_amdgcn_ubfe(w1, 12u, 16u),
                    __builtin_amdgcn_ubfe(w1, 8u, 16u),
                    __builtin_amdgcn_ubfe(w1, 4u, 16u),
                    w1 & 0xFFFFu, bias_c);
                const size_t a_off = static_cast<size_t>(g) * 128u + (kh * 4u + s) * 16u;
#pragma unroll
                for (uint32_t mt = 0u; mt < MT; ++mt) {
                    hymt_i32x2_t af = *reinterpret_cast<
                        const hymt_i32x2_t __attribute__((address_space(1)))*>(arow[mt] + a_off);
                    if (!arow_ok[mt]) {
                        af[0] = 0;
                        af[1] = 0;
                    }
                    acc[mt] = hymt_wmma_i32_16x16x16_i8(af, b, acc[mt]);
                }
            }
            if (kh == 0u || g + 1u < g1) {
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) cur[s] = nxt[s];
            }
        }
#pragma unroll
        for (uint32_t mt = 0u; mt < MT; ++mt) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t m = m0 + mt * 16u + half * 8u + i;
                const float sa = m < rows ? scales[static_cast<size_t>(m) * k_groups + g] : 0.0f;
                accf[mt][i] += static_cast<float>(acc[mt][i]) * sa;
            }
        }
    }

#pragma unroll
    for (uint32_t mt = 0u; mt < MT; ++mt) {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t m = m0 + mt * 16u + half * 8u + i;
            if (m < rows) {
                yslice[static_cast<size_t>(m) * n + n0 + col] =
                    accf[mt][i] * ::shelf::quantization::exl3::kExl3Int8GridStep;
            }
        }
    }
}

template <uint32_t H, uint32_t F, uint32_t MT, bool FP8_KV>
__global__ __launch_bounds__(kMegaThreads) __attribute__((amdgpu_waves_per_eu(8)))
void hunyuan_persistent_verify_kernel(HunyuanVerifyMegakernelArgs a) {
    constexpr uint32_t kKv = H / 4u;
    constexpr uint32_t kQHeads = H / 128u;
    constexpr uint32_t kKvHeads = kKv / 128u;
    constexpr uint32_t kHGroups = H / 128u;
    constexpr uint32_t kFGroups = F / 128u;
    constexpr uint32_t kHGroupsPerCta = 8u;
    constexpr uint32_t kHNormCtasPerProj = kHGroups / kHGroupsPerCta;

    struct SharedVerifyCtx {
        HunyuanVerifyWorkspaceView ws;
        uint32_t qkv_splits;
        uint32_t o_splits;
        uint32_t gu_splits;
        uint32_t down_splits;
        uint32_t num_rb;
        uint32_t attn_splits;
        uint32_t page_tokens;
        uint32_t num_pages;
        uint32_t grid_size;
        uint32_t rows;
        uint32_t layer_count;
        uint32_t bad;
        uint32_t max_pos;
    };

    __shared__ alignas(16) union {
        bf16_t res[H];
        struct {
            float acc[8][128];
            float sums[8];
            float maxima[8];
        } attn;
    } smem;
    __shared__ float s_wsum[8];
    __shared__ volatile SharedVerifyCtx s_ctx_storage;
    auto& s_ctx = const_cast<SharedVerifyCtx&>(s_ctx_storage);

    const uint32_t b = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (tid == 0u) {
        s_ctx.grid_size = a.grid_size;
        s_ctx.rows = a.rows;
        s_ctx.layer_count = a.layer_count;
        s_ctx.page_tokens = FP8_KV ? a.kv_fp8.page_tokens : a.kv_bf16.page_tokens;
        s_ctx.num_pages = FP8_KV ? a.kv_fp8.num_pages : a.kv_bf16.num_pages;
        s_ctx.bad = 0u;
        s_ctx.max_pos = 0u;
        s_ctx.ws = make_verify_workspace_view(a.workspace, H, F, a.rows, a.grid_size, MT);
        verify_stage_splits(
            a.rows, a.grid_size, MT,
            s_ctx.qkv_splits, s_ctx.o_splits, s_ctx.gu_splits, s_ctx.down_splits);
        s_ctx.num_rb = (a.rows + 16u * MT - 1u) / (16u * MT);
    }
    __syncthreads();

    if (tid < s_ctx.rows) {
        const uint32_t pos = a.positions[tid];
        const uint32_t slot = a.slots[tid];
        const uint32_t pt = s_ctx.page_tokens;
        bool ok = slot < a.table.max_sequences && pos != UINT32_MAX &&
                  pos / pt < a.table.block_table_stride;
        if (ok) {
            const uint32_t page =
                a.table.block_tables[static_cast<size_t>(slot) * a.table.block_table_stride +
                                     pos / pt];
            ok = page < s_ctx.num_pages;
        }
        if (!ok) {
            atomicOr(&s_ctx.bad, 1u);
        } else {
            atomicMax(&s_ctx.max_pos, pos);
        }
    }
    __syncthreads();
    if (s_ctx.bad != 0u) {
        if (b == 0u && tid == 0u && a.error_word) atomicOr(a.error_word, 1u);
        return;
    }
    if (tid == 0u) {
        const uint32_t total_rh = s_ctx.rows * kQHeads;
        uint32_t as = 1u;
        if (total_rh < s_ctx.grid_size && s_ctx.max_pos >= 32u) {
            as = min(s_ctx.grid_size / total_rh, 8u);
            if (as == 0u) as = 1u;
        }
        s_ctx.attn_splits = as;
    }
    __syncthreads();

    const float eps = vector_live(a.eps);
    const float scale = vector_live(a.scale);
    const auto* const weights = vector_live(a.weights);
    const auto* const params = vector_live(a.params);
    uint32_t epoch = 0u;

    auto w_trellis = [&](uint16_t idx) {
        return reinterpret_cast<const uint32_t*>(weights[idx].payload.exl3.codes);
    };
    auto w_suh = [&](uint16_t idx) {
        return static_cast<const uint16_t*>(weights[idx].payload.exl3.suh);
    };
    auto w_svh = [&](uint16_t idx) {
        return static_cast<const uint16_t*>(weights[idx].payload.exl3.svh);
    };
    auto p_norm = [&](uint16_t idx) {
        return static_cast<const bf16_t*>(params[idx].device_ptr);
    };

    {
        const uint32_t rows = vector_live(s_ctx.rows);
        const uint32_t grid_size = vector_live(s_ctx.grid_size);
        const uint32_t h_codes_proj = rows * H;
        const uint32_t h_scales_proj = rows * kHGroups;
        const auto& l0 = a.layers[0];
        const bf16_t* inw = p_norm(l0.params[HunyuanInputNorm]);
        if constexpr (MT == 1u) {
            const uint32_t tasks = rows * 3u * kHNormCtasPerProj;
            for (uint32_t task = b; task < tasks; task += grid_size) {
                const uint32_t blk = task % kHNormCtasPerProj;
                const uint32_t tmp = task / kHNormCtasPerProj;
                const uint32_t proj = tmp % 3u;
                const uint32_t m = tmp / 3u;
                const bf16_t* row_in = vector_live(a.input) + static_cast<size_t>(m) * H;
                float sum = 0.0f;
                for (uint32_t i = tid; i < H; i += kMegaThreads) {
                    const float v = bf16_to_f32(row_in[i]);
                    sum += v * v;
                }
                sum = wave_sum_f32(sum);
                if (lane == 0u) s_wsum[wave] = sum;
                __syncthreads();
                float total = 0.0f;
#pragma unroll
                for (uint32_t ww = 0u; ww < 8u; ++ww) total += s_wsum[ww];
                const float inv = rsqrtf(total / static_cast<float>(H) + eps);
                const uint32_t head = blk * kHGroupsPerCta + wave;
                const uint32_t col = head * 128u + lane * 4u;
                const uint2 xr = *reinterpret_cast<const uint2*>(row_in + col);
                const uint2 wr = *reinterpret_cast<const uint2*>(inw + col);
                auto nm = [&](uint16_t xb, uint16_t wb) {
                    return rounded(rounded(bf16_bits_to_f32(xb) * inv) * bf16_bits_to_f32(wb));
                };
                rotate_raw_row(
                    w_suh(l0.weights[proj]),
                    vector_live(s_ctx.ws.codes) + proj * h_codes_proj,
                    vector_live(s_ctx.ws.scales) + proj * h_scales_proj,
                    m, H, head,
                    {nm(xr.x & 0xFFFFu, wr.x & 0xFFFFu), nm(xr.x >> 16u, wr.x >> 16u),
                     nm(xr.y & 0xFFFFu, wr.y & 0xFFFFu), nm(xr.y >> 16u, wr.y >> 16u)});
                __syncthreads();
            }
        } else {
            for (uint32_t m = b; m < rows; m += grid_size) {
                const bf16_t* row_in = vector_live(a.input) + static_cast<size_t>(m) * H;
                float sum = 0.0f;
                for (uint32_t i = tid; i < H; i += kMegaThreads) {
                    const bf16_t xb = row_in[i];
                    smem.res[i] = xb;
                    const float v = bf16_to_f32(xb);
                    sum += v * v;
                }
                sum = wave_sum_f32(sum);
                if (lane == 0u) s_wsum[wave] = sum;
                __syncthreads();
                float total = 0.0f;
#pragma unroll
                for (uint32_t ww = 0u; ww < 8u; ++ww) total += s_wsum[ww];
                const float inv = rsqrtf(total / static_cast<float>(H) + eps);
                for (uint32_t blk = 0u; blk < kHNormCtasPerProj; ++blk) {
                    const uint32_t head = blk * kHGroupsPerCta + wave;
                    const uint32_t col = head * 128u + lane * 4u;
                    const uint2 xr = *reinterpret_cast<const uint2*>(smem.res + col);
                    const uint2 wr = *reinterpret_cast<const uint2*>(inw + col);
                    auto nm = [&](uint16_t xb, uint16_t wb) {
                        return rounded(rounded(bf16_bits_to_f32(xb) * inv) * bf16_bits_to_f32(wb));
                    };
                    const float4 nv = {
                        nm(xr.x & 0xFFFFu, wr.x & 0xFFFFu), nm(xr.x >> 16u, wr.x >> 16u),
                        nm(xr.y & 0xFFFFu, wr.y & 0xFFFFu), nm(xr.y >> 16u, wr.y >> 16u)};
                    for (uint32_t proj = 0u; proj < 3u; ++proj) {
                        rotate_raw_row(
                            w_suh(l0.weights[proj]),
                            vector_live(s_ctx.ws.codes) + proj * h_codes_proj,
                            vector_live(s_ctx.ws.scales) + proj * h_scales_proj,
                            m, H, head, nv);
                    }
                }
                __syncthreads();
            }
        }
        mega_grid_barrier_raw(s_ctx.ws.arrival, s_ctx.ws.epoch, grid_size, ++epoch);
    }

    const bf16_t* cur_in = vector_live(a.input);
    for (uint32_t layer = 0u; layer < s_ctx.layer_count; ++layer) {
        const auto& l = a.layers[layer];
        const uint32_t rows = vector_live(s_ctx.rows);
        const uint32_t grid_size = vector_live(s_ctx.grid_size);
        const uint32_t h_codes_proj = rows * H;
        const uint32_t h_scales_proj = rows * kHGroups;

#pragma nounroll
        for (uint32_t stage = 0u; stage < 4u; ++stage) {
            const uint32_t proj_count = (stage == 0u) ? 3u : ((stage == 2u) ? 2u : 1u);
            const uint32_t first_proj = (stage == 0u) ? 0u : ((stage == 1u) ? 3u : ((stage == 2u) ? 4u : 6u));
            const uint32_t k_dim = (stage == 3u) ? F : H;
            const uint32_t k_groups = (stage == 3u) ? kFGroups : kHGroups;
            const uint32_t splits = (stage == 0u) ? s_ctx.qkv_splits
                                  : ((stage == 1u) ? s_ctx.o_splits
                                  : ((stage == 2u) ? s_ctx.gu_splits : s_ctx.down_splits));
            const uint32_t gps = (k_groups + splits - 1u) / splits;
            const uint32_t num_rb = s_ctx.num_rb;

            uint32_t task_base = 0u;
            size_t accum_base = 0u;
#pragma nounroll
            for (uint32_t p = 0u; p < proj_count; ++p) {
                const uint32_t pid = first_proj + p;
                const uint32_t n_dim = (pid == HunyuanK || pid == HunyuanV) ? kKv
                                     : ((pid == HunyuanGate || pid == HunyuanUp) ? F : H);
                const uint32_t n_blocks = n_dim >> 7u;
                const uint32_t p_tasks = num_rb * n_blocks * splits;
                const uint32_t task_end = task_base + p_tasks;
                const uint32_t* trellis = w_trellis(l.weights[pid]);
                const int8_t* p_codes = (stage == 3u) ? s_ctx.ws.codes : (s_ctx.ws.codes + p * h_codes_proj);
                const float* p_scales = (stage == 3u) ? s_ctx.ws.scales : (s_ctx.ws.scales + p * h_scales_proj);
                for (uint32_t task = b; task < task_end; task += grid_size) {
                    if (task >= task_base) {
                        const uint32_t lt = task - task_base;
                        const uint32_t rb = lt % num_rb;
                        const uint32_t rem = lt / num_rb;
                        const uint32_t nb = rem % n_blocks;
                        const uint32_t sp = rem / n_blocks;
                        gemm_exl3_4bit_wmma<8u, MT>(
                            p_codes, p_scales, trellis, s_ctx.ws.accum + accum_base,
                            rows, n_dim, k_dim, gps, rb, nb, sp);
                    }
                }
                task_base = task_end;
                accum_base += static_cast<size_t>(rows) * n_dim * splits;
            }
            mega_grid_barrier_raw(s_ctx.ws.arrival, s_ctx.ws.epoch, grid_size, ++epoch);

            if (stage == 0u) {
                const uint32_t heads_per_row = kQHeads + kKvHeads;
                const uint32_t total_head_tasks = rows * heads_per_row;
                const uint32_t qkv_sp = vector_live(s_ctx.qkv_splits);
                const uint32_t pt = vector_live(s_ctx.page_tokens);
                const uint32_t np = vector_live(s_ctx.num_pages);
                const double* const inv_freq = vector_live(a.inv_freq);
                const uint32_t* const positions_ptr = vector_live(a.positions);
                const uint32_t* const slots_ptr = vector_live(a.slots);
                const uint32_t* const block_tables = vector_live(a.table.block_tables);
                const uint32_t block_table_stride = vector_live(a.table.block_table_stride);
                uint32_t* const error_word = vector_live(a.error_word);
                const uint32_t fbase = (lane & 15u) * 4u;
                for (uint32_t htask = b + wave * grid_size; htask < total_head_tasks; htask += grid_size * 8u) {
                    const uint32_t m = htask / heads_per_row;
                    const uint32_t head_idx = htask % heads_per_row;
                    const bool is_q = head_idx < kQHeads;
                    const uint32_t h = is_q ? head_idx : (head_idx - kQHeads);
                    const uint32_t pos = positions_ptr[m];
                    const float4 v = is_q
                        ? restore_raw_row(vector_live(s_ctx.ws.accum), w_svh(l.weights[HunyuanQ]), rows, H, qkv_sp, m, h)
                        : restore_raw_row(
                              vector_live(s_ctx.ws.accum) + static_cast<size_t>(rows) * H * qkv_sp,
                              w_svh(l.weights[HunyuanK]), rows, kKv, qkv_sp, m, h);
                    const float px = __shfl_xor(v.x, 16, 32);
                    const float py = __shfl_xor(v.y, 16, 32);
                    const float pz = __shfl_xor(v.z, 16, 32);
                    const float pw = __shfl_xor(v.w, 16, 32);
                    auto rope1 = [&](float vx, float px_v, uint32_t j) -> float {
                        const float ang = static_cast<float>(pos) * static_cast<float>(inv_freq[fbase + j]);
                        const float cs = rounded(cosf(ang));
                        const float sn = rounded(sinf(ang));
                        const float lhs = rounded(vx * cs);
                        const float rhs = rounded(px_v * sn);
                        return rounded(lane < 16u ? (lhs - rhs) : (lhs + rhs));
                    };
                    const float r0 = rope1(v.x, px, 0u);
                    const float r1 = rope1(v.y, py, 1u);
                    const float r2 = rope1(v.z, pz, 2u);
                    const float r3 = rope1(v.w, pw, 3u);
                    const float sq = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
                    const float inv = rsqrtf(wave_sum_f32(sq) / 128.0f + eps);
                    const bf16_t* nw = p_norm(l.params[is_q ? HunyuanQNorm : HunyuanKNorm]);
                    const uint2 wr = *reinterpret_cast<const uint2*>(nw + lane * 4u);
                    const float n0 = rounded(rounded(r0 * inv) * bf16_bits_to_f32(wr.x & 0xFFFFu));
                    const float n1 = rounded(rounded(r1 * inv) * bf16_bits_to_f32(wr.x >> 16u));
                    const float n2 = rounded(rounded(r2 * inv) * bf16_bits_to_f32(wr.y & 0xFFFFu));
                    const float n3 = rounded(rounded(r3 * inv) * bf16_bits_to_f32(wr.y >> 16u));
                    if (is_q) {
                        const uint16_t q0 = f32_to_bf16_rne_device(n0);
                        const uint16_t q1 = f32_to_bf16_rne_device(n1);
                        const uint16_t q2 = f32_to_bf16_rne_device(n2);
                        const uint16_t q3 = f32_to_bf16_rne_device(n3);
                        *reinterpret_cast<uint2*>(
                            vector_live(s_ctx.ws.residual) + static_cast<size_t>(m) * H + h * 128u + lane * 4u) =
                            make_uint2(
                                static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16u),
                                static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16u));
                    } else {
                        const float4 vv = restore_raw_row(
                            vector_live(s_ctx.ws.accum) + static_cast<size_t>(rows) * (H + kKv) * qkv_sp,
                            w_svh(l.weights[HunyuanV]), rows, kKv, qkv_sp, m, h);
                        const uint32_t slot = slots_ptr[m];
                        const uint32_t page =
                            block_tables[static_cast<size_t>(slot) * block_table_stride + pos / pt];
                        const uint32_t off = pos % pt;
                        if constexpr (!FP8_KV) {
                            const size_t dst = static_cast<size_t>(layer) * vector_live(a.kv_bf16.elems_per_layer) +
                                               static_cast<size_t>(page) * vector_live(a.kv_bf16.elems_per_page) +
                                               static_cast<size_t>(off) * vector_live(a.kv_bf16.elems_per_token) +
                                               h * 128u + lane * 4u;
                            const uint16_t k0 = f32_to_bf16_rne_device(n0);
                            const uint16_t k1 = f32_to_bf16_rne_device(n1);
                            const uint16_t k2 = f32_to_bf16_rne_device(n2);
                            const uint16_t k3 = f32_to_bf16_rne_device(n3);
                            const uint16_t v0 = f32_to_bf16_rne_device(vv.x);
                            const uint16_t v1 = f32_to_bf16_rne_device(vv.y);
                            const uint16_t v2 = f32_to_bf16_rne_device(vv.z);
                            const uint16_t v3 = f32_to_bf16_rne_device(vv.w);
                            *reinterpret_cast<uint2*>(vector_live(a.kv_bf16.k_pool) + dst) = make_uint2(
                                static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16u),
                                static_cast<uint32_t>(k2) | (static_cast<uint32_t>(k3) << 16u));
                            *reinterpret_cast<uint2*>(vector_live(a.kv_bf16.v_pool) + dst) = make_uint2(
                                static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16u),
                                static_cast<uint32_t>(v2) | (static_cast<uint32_t>(v3) << 16u));
                        } else {
                            const float kpeak = wave_max_f32(
                                fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3))));
                            const float vpeak = wave_max_f32(
                                fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w))));
                            constexpr float kMinFp8ScalePeak = kFp8Max * 1.17549435e-38f;
                            const float cur_ks = (kpeak < kMinFp8ScalePeak) ? 1.0f : (kpeak * kInvFp8Max);
                            const float cur_vs = (vpeak < kMinFp8ScalePeak) ? 1.0f : (vpeak * kInvFp8Max);
                            const float inv_ks = (kpeak < kMinFp8ScalePeak) ? 1.0f : (kFp8Max * mega_fast_rcp(kpeak));
                            const float inv_vs = (vpeak < kMinFp8ScalePeak) ? 1.0f : (kFp8Max * mega_fast_rcp(vpeak));
                            const uint32_t kq4 = mega_fp8_encode_x4(
                                n0 * inv_ks, n1 * inv_ks, n2 * inv_ks, n3 * inv_ks);
                            const uint32_t vq4 = mega_fp8_encode_x4(
                                vv.x * inv_vs, vv.y * inv_vs, vv.z * inv_vs, vv.w * inv_vs);
                            const size_t dst = static_cast<size_t>(layer) * vector_live(a.kv_fp8.elems_per_layer) +
                                               static_cast<size_t>(page) * vector_live(a.kv_fp8.elems_per_page) +
                                               static_cast<size_t>(off) * vector_live(a.kv_fp8.elems_per_token) +
                                               h * 128u + lane * 4u;
                            *reinterpret_cast<uint32_t*>(vector_live(a.kv_fp8.k_pool) + dst) = kq4;
                            *reinterpret_cast<uint32_t*>(vector_live(a.kv_fp8.v_pool) + dst) = vq4;
                            if (lane == 0u) {
                                const size_t si = (static_cast<size_t>(layer) * np * pt +
                                    static_cast<size_t>(page) * pt + off) * kKvHeads + h;
                                vector_live(a.kv_fp8.k_scale_pool)[si] = cur_ks;
                                vector_live(a.kv_fp8.v_scale_pool)[si] = cur_vs;
                            }
                        }
                    }
                }
                mega_grid_barrier_raw(s_ctx.ws.arrival, s_ctx.ws.epoch, grid_size, ++epoch);

                const uint32_t total_rh = rows * kQHeads;
                const uint32_t attn_splits = vector_live(s_ctx.attn_splits);
                const uint32_t total_attn_tasks = total_rh * attn_splits;
                for (uint32_t task = b; task < total_attn_tasks; task += grid_size) {
                    const uint32_t rh = task % total_rh;
                    const uint32_t sp = task / total_rh;
                    const uint32_t m = rh / kQHeads;
                    const uint32_t h = rh % kQHeads;
                    const uint32_t kh = h >> 2u;
                    const uint32_t pos = positions_ptr[m];
                    const uint32_t slot = slots_ptr[m];
                    const uint32_t total_pages = pos / pt + 1u;
                    const uint32_t last_logical = total_pages - 1u;
                    if (sp >= total_pages) {
                        if (tid == 0u) {
                            s_ctx.ws.attn_partials[task].maximum = -FLT_MAX;
                            s_ctx.ws.attn_partials[task].denominator = 0.0f;
                        }
                        continue;
                    }
                    const uint32_t* tbl =
                        block_tables + static_cast<size_t>(slot) * block_table_stride;
                    const uint2 qb = *reinterpret_cast<const uint2*>(
                        vector_live(s_ctx.ws.residual) + static_cast<size_t>(m) * H + h * 128u + lane * 4u);
                    float4 qr = make_float4(
                        bf16_bits_to_f32(qb.x & 0xFFFFu), bf16_bits_to_f32(qb.x >> 16u),
                        bf16_bits_to_f32(qb.y & 0xFFFFu), bf16_bits_to_f32(qb.y >> 16u));
                    if constexpr (FP8_KV) {
                        const float sl = scale * kLog2E;
                        qr.x *= sl; qr.y *= sl; qr.z *= sl; qr.w *= sl;
                    }
                    float sum = 0.0f, mx = -FLT_MAX;
                    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                    for (int32_t logical_i = static_cast<int32_t>(last_logical - sp);
                         logical_i >= 0;
                         logical_i -= static_cast<int32_t>(attn_splits)) {
                        const uint32_t logical = static_cast<uint32_t>(logical_i);
                        const uint32_t page = tbl[logical];
                        if (page >= np) {
                            if (tid == 0u) atomicOr(error_word, 1u);
                            break;
                        }
                        const uint32_t start = logical * pt;
                        const uint32_t lim = min(pt, pos - start + 1u);
                        if constexpr (!FP8_KV) {
                            const size_t pbase = static_cast<size_t>(layer) * vector_live(a.kv_bf16.elems_per_layer) +
                                                 static_cast<size_t>(page) * vector_live(a.kv_bf16.elems_per_page) +
                                                 kh * 128u + lane * 4u;
                            const auto* kp = vector_live(a.kv_bf16.k_pool);
                            const auto* vp = vector_live(a.kv_bf16.v_pool);
                            const uint32_t ept = vector_live(a.kv_bf16.elems_per_token);
                            for (uint32_t off = wave; off < lim; off += 8u) {
                                const size_t idx = pbase + static_cast<size_t>(off) * ept;
                                const uint2 kr = *reinterpret_cast<const uint2*>(kp + idx);
                                const uint2 vr = *reinterpret_cast<const uint2*>(vp + idx);
                                const float k0 = bf16_bits_to_f32(kr.x & 0xFFFFu);
                                const float k1 = bf16_bits_to_f32(kr.x >> 16u);
                                const float k2 = bf16_bits_to_f32(kr.y & 0xFFFFu);
                                const float k3 = bf16_bits_to_f32(kr.y >> 16u);
                                const float v0 = bf16_bits_to_f32(vr.x & 0xFFFFu);
                                const float v1 = bf16_bits_to_f32(vr.x >> 16u);
                                const float v2 = bf16_bits_to_f32(vr.y & 0xFFFFu);
                                const float v3 = bf16_bits_to_f32(vr.y >> 16u);
                                const float dot = qr.x * k0 + qr.y * k1 + qr.z * k2 + qr.w * k3;
                                const float score = wave_sum_f32(dot) * scale;
                                const float next = fmaxf(mx, score);
                                const float alpha = __expf(mx - next);
                                const float wt = __expf(score - next);
                                sum = sum * alpha + wt;
                                mx = next;
                                acc0 = acc0 * alpha + wt * v0;
                                acc1 = acc1 * alpha + wt * v1;
                                acc2 = acc2 * alpha + wt * v2;
                                acc3 = acc3 * alpha + wt * v3;
                            }
                        } else {
                            const size_t pbase = static_cast<size_t>(layer) * vector_live(a.kv_fp8.elems_per_layer) +
                                                 static_cast<size_t>(page) * vector_live(a.kv_fp8.elems_per_page) +
                                                 kh * 128u + lane * 4u;
                            const size_t scale_layer = static_cast<size_t>(layer) * np * pt * kKvHeads;
                            const auto* kp = vector_live(a.kv_fp8.k_pool);
                            const auto* vp = vector_live(a.kv_fp8.v_pool);
                            const auto* ksp = vector_live(a.kv_fp8.k_scale_pool);
                            const auto* vsp = vector_live(a.kv_fp8.v_scale_pool);
                            const uint32_t ept = vector_live(a.kv_fp8.elems_per_token);
                            for (uint32_t off = wave; off < lim; off += 8u) {
                                const size_t idx = pbase + static_cast<size_t>(off) * ept;
                                const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kp + idx);
                                const uint32_t v4 = *reinterpret_cast<const uint32_t*>(vp + idx);
                                const size_t si = scale_layer + (static_cast<size_t>(page) * pt + off) * kKvHeads + kh;
                                const float ks_tok = ksp[si];
                                const float vs_tok = vsp[si];
                                const float4 kf = mega_fp8_decode_x4(k4);
                                const float4 vf = mega_fp8_decode_x4(v4);
                                const float dot = qr.x * kf.x + qr.y * kf.y + qr.z * kf.z + qr.w * kf.w;
                                const float score = wave_sum_f32(dot) * ks_tok;
                                const float next = fmaxf(mx, score);
                                const float alpha = mega_fast_exp2(mx - next);
                                const float wt = mega_fast_exp2(score - next);
                                const float vw = wt * vs_tok;
                                sum = fmaf(sum, alpha, wt);
                                mx = next;
                                acc0 = fmaf(vw, vf.x, acc0 * alpha);
                                acc1 = fmaf(vw, vf.y, acc1 * alpha);
                                acc2 = fmaf(vw, vf.z, acc2 * alpha);
                                acc3 = fmaf(vw, vf.w, acc3 * alpha);
                            }
                        }
                    }
                    if (lane == 0u) {
                        smem.attn.sums[wave] = sum;
                        smem.attn.maxima[wave] = mx;
                    }
                    *reinterpret_cast<float4*>(smem.attn.acc[wave] + lane * 4u) = {acc0, acc1, acc2, acc3};
                    __syncthreads();
                    if (wave == 0u) {
                        float m_max = -FLT_MAX;
#pragma unroll
                        for (uint32_t ww = 0u; ww < 8u; ++ww)
                            if (smem.attn.sums[ww] > 0.0f) m_max = fmaxf(m_max, smem.attn.maxima[ww]);
                        float4 r{};
                        float denom = 0.0f;
#pragma unroll
                        for (uint32_t ww = 0u; ww < 8u; ++ww) {
                            const float wt = smem.attn.sums[ww] > 0.0f
                                ? (FP8_KV ? mega_fast_exp2(smem.attn.maxima[ww] - m_max) : __expf(smem.attn.maxima[ww] - m_max))
                                : 0.0f;
                            denom += smem.attn.sums[ww] * wt;
                            const float4 av = *reinterpret_cast<const float4*>(smem.attn.acc[ww] + lane * 4u);
                            r.x += av.x * wt; r.y += av.y * wt; r.z += av.z * wt; r.w += av.w * wt;
                        }
                        if (attn_splits == 1u) {
                            const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
                            rotate_raw_row(
                                w_suh(l.weights[HunyuanO]), vector_live(s_ctx.ws.codes),
                                vector_live(s_ctx.ws.scales), m, H, h,
                                {rounded(r.x * inv_d), rounded(r.y * inv_d),
                                 rounded(r.z * inv_d), rounded(r.w * inv_d)});
                        } else {
                            auto* ap = vector_live(s_ctx.ws.attn_partials);
                            ap[task].values[lane] = r;
                            if (lane == 0u) {
                                ap[task].maximum = m_max;
                                ap[task].denominator = denom;
                            }
                        }
                    }
                    __syncthreads();
                }
                mega_grid_barrier_raw(s_ctx.ws.arrival, s_ctx.ws.epoch, grid_size, ++epoch);

                if (attn_splits > 1u) {
                    if (b < total_rh && wave == 0u) {
                        const uint32_t m = b / kQHeads;
                        const uint32_t h = b % kQHeads;
                        const auto* ap = vector_live(s_ctx.ws.attn_partials);
                        float m_max = -FLT_MAX;
                        for (uint32_t sp = 0u; sp < attn_splits; ++sp) {
                            const uint32_t idx = sp * total_rh + b;
                            if (ap[idx].denominator > 0.0f) {
                                m_max = fmaxf(m_max, ap[idx].maximum);
                            }
                        }
                        float4 r{};
                        float denom = 0.0f;
                        for (uint32_t sp = 0u; sp < attn_splits; ++sp) {
                            const uint32_t idx = sp * total_rh + b;
                            const float sd = ap[idx].denominator;
                            if (sd <= 0.0f) continue;
                            const float wt = FP8_KV ? mega_fast_exp2(ap[idx].maximum - m_max)
                                                    : __expf(ap[idx].maximum - m_max);
                            denom += sd * wt;
                            const float4 av = ap[idx].values[lane];
                            r.x += av.x * wt; r.y += av.y * wt; r.z += av.z * wt; r.w += av.w * wt;
                        }
                        const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
                        rotate_raw_row(
                            w_suh(l.weights[HunyuanO]), vector_live(s_ctx.ws.codes),
                            vector_live(s_ctx.ws.scales), m, H, h,
                            {rounded(r.x * inv_d), rounded(r.y * inv_d),
                             rounded(r.z * inv_d), rounded(r.w * inv_d)});
                    }
                    mega_grid_barrier_raw(s_ctx.ws.arrival, s_ctx.ws.epoch, grid_size, ++epoch);
                }
            } else if (stage == 1u) {
                const uint32_t o_sp = vector_live(s_ctx.o_splits);
                const uint16_t* o_svh = w_svh(l.weights[HunyuanO]);
                const bf16_t* pnw = p_norm(l.params[HunyuanPostNorm]);
                if constexpr (MT == 1u) {
                    const uint32_t tasks = rows * 2u * kHNormCtasPerProj;
                    for (uint32_t task = b; task < tasks; task += grid_size) {
                        const uint32_t blk = task % kHNormCtasPerProj;
                        const uint32_t tmp = task / kHNormCtasPerProj;
                        const uint32_t proj = tmp % 2u;
                        const uint32_t m = tmp / 2u;
                        const bf16_t* row_cur = cur_in + static_cast<size_t>(m) * H;
                        bf16_t* row_res = vector_live(s_ctx.ws.residual) + static_cast<size_t>(m) * H;
                        float sum = 0.0f;
                        for (uint32_t g = wave; g < kHGroups; g += 8u) {
                            const float4 ov = restore_raw_row(vector_live(s_ctx.ws.accum), o_svh, rows, H, o_sp, m, g);
                            const uint32_t col = g * 128u + lane * 4u;
                            const uint2 xr = *reinterpret_cast<const uint2*>(row_cur + col);
                            const uint16_t r0 = f32_to_bf16_rne_device(ov.x + bf16_bits_to_f32(xr.x & 0xFFFFu));
                            const uint16_t r1 = f32_to_bf16_rne_device(ov.y + bf16_bits_to_f32(xr.x >> 16u));
                            const uint16_t r2 = f32_to_bf16_rne_device(ov.z + bf16_bits_to_f32(xr.y & 0xFFFFu));
                            const uint16_t r3 = f32_to_bf16_rne_device(ov.w + bf16_bits_to_f32(xr.y >> 16u));
                            const uint2 pk = make_uint2(
                                static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16u),
                                static_cast<uint32_t>(r2) | (static_cast<uint32_t>(r3) << 16u));
                            if (proj == 0u && blk == 0u) *reinterpret_cast<uint2*>(row_res + col) = pk;
                            *reinterpret_cast<uint2*>(smem.res + col) = pk;
                            const float f0 = bf16_bits_to_f32(r0), f1 = bf16_bits_to_f32(r1);
                            const float f2 = bf16_bits_to_f32(r2), f3 = bf16_bits_to_f32(r3);
                            sum += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
                        }
                        sum = wave_sum_f32(sum);
                        if (lane == 0u) s_wsum[wave] = sum;
                        __syncthreads();
                        float total = 0.0f;
#pragma unroll
                        for (uint32_t ww = 0u; ww < 8u; ++ww) total += s_wsum[ww];
                        const float inv = rsqrtf(total / static_cast<float>(H) + eps);
                        const uint32_t head = blk * kHGroupsPerCta + wave;
                        const uint32_t col = head * 128u + lane * 4u;
                        const uint2 rv = *reinterpret_cast<const uint2*>(smem.res + col);
                        const uint2 wr = *reinterpret_cast<const uint2*>(pnw + col);
                        auto nm = [&](uint16_t xb, uint16_t wb) {
                            return rounded(rounded(bf16_bits_to_f32(xb) * inv) * bf16_bits_to_f32(wb));
                        };
                        rotate_raw_row(
                            w_suh(l.weights[proj == 0u ? HunyuanGate : HunyuanUp]),
                            vector_live(s_ctx.ws.codes) + proj * h_codes_proj,
                            vector_live(s_ctx.ws.scales) + proj * h_scales_proj,
                            m, H, head,
                            {nm(rv.x & 0xFFFFu, wr.x & 0xFFFFu), nm(rv.x >> 16u, wr.x >> 16u),
                             nm(rv.y & 0xFFFFu, wr.y & 0xFFFFu), nm(rv.y >> 16u, wr.y >> 16u)});
                        __syncthreads();
                    }
                } else {
                    for (uint32_t m = b; m < rows; m += grid_size) {
                        const bf16_t* row_cur = cur_in + static_cast<size_t>(m) * H;
                        bf16_t* row_res = vector_live(s_ctx.ws.residual) + static_cast<size_t>(m) * H;
                        float sum = 0.0f;
                        for (uint32_t g = wave; g < kHGroups; g += 8u) {
                            const float4 ov = restore_raw_row(vector_live(s_ctx.ws.accum), o_svh, rows, H, o_sp, m, g);
                            const uint32_t col = g * 128u + lane * 4u;
                            const uint2 xr = *reinterpret_cast<const uint2*>(row_cur + col);
                            const uint16_t r0 = f32_to_bf16_rne_device(ov.x + bf16_bits_to_f32(xr.x & 0xFFFFu));
                            const uint16_t r1 = f32_to_bf16_rne_device(ov.y + bf16_bits_to_f32(xr.x >> 16u));
                            const uint16_t r2 = f32_to_bf16_rne_device(ov.z + bf16_bits_to_f32(xr.y & 0xFFFFu));
                            const uint16_t r3 = f32_to_bf16_rne_device(ov.w + bf16_bits_to_f32(xr.y >> 16u));
                            const uint2 pk = make_uint2(
                                static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16u),
                                static_cast<uint32_t>(r2) | (static_cast<uint32_t>(r3) << 16u));
                            *reinterpret_cast<uint2*>(row_res + col) = pk;
                            *reinterpret_cast<uint2*>(smem.res + col) = pk;
                            const float f0 = bf16_bits_to_f32(r0), f1 = bf16_bits_to_f32(r1);
                            const float f2 = bf16_bits_to_f32(r2), f3 = bf16_bits_to_f32(r3);
                            sum += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
                        }
                        sum = wave_sum_f32(sum);
                        if (lane == 0u) s_wsum[wave] = sum;
                        __syncthreads();
                        float total = 0.0f;
#pragma unroll
                        for (uint32_t ww = 0u; ww < 8u; ++ww) total += s_wsum[ww];
                        const float inv = rsqrtf(total / static_cast<float>(H) + eps);
                        for (uint32_t blk = 0u; blk < kHNormCtasPerProj; ++blk) {
                            const uint32_t head = blk * kHGroupsPerCta + wave;
                            const uint32_t col = head * 128u + lane * 4u;
                            const uint2 rv = *reinterpret_cast<const uint2*>(smem.res + col);
                            const uint2 wr = *reinterpret_cast<const uint2*>(pnw + col);
                            auto nm = [&](uint16_t xb, uint16_t wb) {
                                return rounded(rounded(bf16_bits_to_f32(xb) * inv) * bf16_bits_to_f32(wb));
                            };
                            const float4 nv = {
                                nm(rv.x & 0xFFFFu, wr.x & 0xFFFFu), nm(rv.x >> 16u, wr.x >> 16u),
                                nm(rv.y & 0xFFFFu, wr.y & 0xFFFFu), nm(rv.y >> 16u, wr.y >> 16u)};
                            rotate_raw_row(w_suh(l.weights[HunyuanGate]), vector_live(s_ctx.ws.codes),
                                           vector_live(s_ctx.ws.scales), m, H, head, nv);
                            rotate_raw_row(w_suh(l.weights[HunyuanUp]),
                                           vector_live(s_ctx.ws.codes) + h_codes_proj,
                                           vector_live(s_ctx.ws.scales) + h_scales_proj, m, H, head, nv);
                        }
                        __syncthreads();
                    }
                }
                mega_grid_barrier_raw(s_ctx.ws.arrival, s_ctx.ws.epoch, grid_size, ++epoch);
            } else if (stage == 2u) {
                const uint32_t total_fg = rows * kFGroups;
                const uint32_t gu_sp = vector_live(s_ctx.gu_splits);
                const float* accum_g = vector_live(s_ctx.ws.accum);
                const float* accum_up = accum_g + static_cast<size_t>(rows) * F * gu_sp;
                for (uint32_t g_idx = b + wave * grid_size; g_idx < total_fg; g_idx += grid_size * 8u) {
                    const uint32_t m = g_idx / kFGroups;
                    const uint32_t g = g_idx % kFGroups;
                    const float4 gv = restore_raw_row(accum_g, w_svh(l.weights[HunyuanGate]), rows, F, gu_sp, m, g);
                    const float4 uv = restore_raw_row(accum_up, w_svh(l.weights[HunyuanUp]), rows, F, gu_sp, m, g);
                    auto prod = [](float gx, float ux) {
                        return rounded(ux * rounded(gx / (1.0f + __expf(-gx))));
                    };
                    rotate_raw_row(
                        w_suh(l.weights[HunyuanDown]), vector_live(s_ctx.ws.codes),
                        vector_live(s_ctx.ws.scales), m, F, g,
                        {prod(gv.x, uv.x), prod(gv.y, uv.y), prod(gv.z, uv.z), prod(gv.w, uv.w)});
                }
                mega_grid_barrier_raw(s_ctx.ws.arrival, s_ctx.ws.epoch, grid_size, ++epoch);
            } else {
                const uint32_t down_sp = vector_live(s_ctx.down_splits);
                const uint16_t* d_svh = w_svh(l.weights[HunyuanDown]);
                const int32_t tap_idx = static_cast<int32_t>(a.layer_tap_index[layer]);
                bf16_t* tap_dst = (tap_idx >= 0) ? vector_live(a.tap_outputs[tap_idx]) : nullptr;
                if (layer + 1u == s_ctx.layer_count) {
                    const uint32_t total_hg = rows * kHGroups;
                    bf16_t* out_base = vector_live(a.output);
                    for (uint32_t g_idx = b + wave * grid_size; g_idx < total_hg; g_idx += grid_size * 8u) {
                        const uint32_t m = g_idx / kHGroups;
                        const uint32_t g = g_idx % kHGroups;
                        const float4 dv = restore_raw_row(vector_live(s_ctx.ws.accum), d_svh, rows, H, down_sp, m, g);
                        const uint32_t col = g * 128u + lane * 4u;
                        const size_t row_off = static_cast<size_t>(m) * H + col;
                        const uint2 rr = *reinterpret_cast<const uint2*>(vector_live(s_ctx.ws.residual) + row_off);
                        const uint16_t o0 = f32_to_bf16_rne_device(dv.x + bf16_bits_to_f32(rr.x & 0xFFFFu));
                        const uint16_t o1 = f32_to_bf16_rne_device(dv.y + bf16_bits_to_f32(rr.x >> 16u));
                        const uint16_t o2 = f32_to_bf16_rne_device(dv.z + bf16_bits_to_f32(rr.y & 0xFFFFu));
                        const uint16_t o3 = f32_to_bf16_rne_device(dv.w + bf16_bits_to_f32(rr.y >> 16u));
                        const uint2 pk = make_uint2(
                            static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16u),
                            static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16u));
                        *reinterpret_cast<uint2*>(out_base + row_off) = pk;
                        if (tap_dst != nullptr) {
                            *reinterpret_cast<uint2*>(tap_dst + row_off) = pk;
                        }
                    }
                } else {
                    const auto& next_l = a.layers[layer + 1u];
                    const bf16_t* inw = p_norm(next_l.params[HunyuanInputNorm]);
                    if constexpr (MT == 1u) {
                        const uint32_t tasks = rows * 3u * kHNormCtasPerProj;
                        for (uint32_t task = b; task < tasks; task += grid_size) {
                            const uint32_t blk = task % kHNormCtasPerProj;
                            const uint32_t tmp = task / kHNormCtasPerProj;
                            const uint32_t proj = tmp % 3u;
                            const uint32_t m = tmp / 3u;
                            const bf16_t* row_res = vector_live(s_ctx.ws.residual) + static_cast<size_t>(m) * H;
                            bf16_t* row_hid = vector_live(s_ctx.ws.hidden) + static_cast<size_t>(m) * H;
                            bf16_t* row_tap = (tap_dst != nullptr) ? (tap_dst + static_cast<size_t>(m) * H) : nullptr;
                            float sum = 0.0f;
                            for (uint32_t g = wave; g < kHGroups; g += 8u) {
                                const float4 dv = restore_raw_row(vector_live(s_ctx.ws.accum), d_svh, rows, H, down_sp, m, g);
                                const uint32_t col = g * 128u + lane * 4u;
                                const uint2 rr = *reinterpret_cast<const uint2*>(row_res + col);
                                const uint16_t h0 = f32_to_bf16_rne_device(dv.x + bf16_bits_to_f32(rr.x & 0xFFFFu));
                                const uint16_t h1 = f32_to_bf16_rne_device(dv.y + bf16_bits_to_f32(rr.x >> 16u));
                                const uint16_t h2 = f32_to_bf16_rne_device(dv.z + bf16_bits_to_f32(rr.y & 0xFFFFu));
                                const uint16_t h3 = f32_to_bf16_rne_device(dv.w + bf16_bits_to_f32(rr.y >> 16u));
                                const uint2 pk = make_uint2(
                                    static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16u),
                                    static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16u));
                                if (proj == 0u && blk == 0u) {
                                    *reinterpret_cast<uint2*>(row_hid + col) = pk;
                                    if (row_tap != nullptr) *reinterpret_cast<uint2*>(row_tap + col) = pk;
                                }
                                *reinterpret_cast<uint2*>(smem.res + col) = pk;
                                const float f0 = bf16_bits_to_f32(h0), f1 = bf16_bits_to_f32(h1);
                                const float f2 = bf16_bits_to_f32(h2), f3 = bf16_bits_to_f32(h3);
                                sum += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
                            }
                            sum = wave_sum_f32(sum);
                            if (lane == 0u) s_wsum[wave] = sum;
                            __syncthreads();
                            float total = 0.0f;
#pragma unroll
                            for (uint32_t ww = 0u; ww < 8u; ++ww) total += s_wsum[ww];
                            const float inv = rsqrtf(total / static_cast<float>(H) + eps);
                            const uint32_t head = blk * kHGroupsPerCta + wave;
                            const uint32_t col = head * 128u + lane * 4u;
                            const uint2 hv = *reinterpret_cast<const uint2*>(smem.res + col);
                            const uint2 wr = *reinterpret_cast<const uint2*>(inw + col);
                            auto nm = [&](uint16_t xb, uint16_t wb) {
                                return rounded(rounded(bf16_bits_to_f32(xb) * inv) * bf16_bits_to_f32(wb));
                            };
                            rotate_raw_row(
                                w_suh(next_l.weights[proj]),
                                vector_live(s_ctx.ws.codes) + proj * h_codes_proj,
                                vector_live(s_ctx.ws.scales) + proj * h_scales_proj,
                                m, H, head,
                                {nm(hv.x & 0xFFFFu, wr.x & 0xFFFFu), nm(hv.x >> 16u, wr.x >> 16u),
                                 nm(hv.y & 0xFFFFu, wr.y & 0xFFFFu), nm(hv.y >> 16u, wr.y >> 16u)});
                            __syncthreads();
                        }
                    } else {
                        for (uint32_t m = b; m < rows; m += grid_size) {
                            const bf16_t* row_res = vector_live(s_ctx.ws.residual) + static_cast<size_t>(m) * H;
                            bf16_t* row_hid = vector_live(s_ctx.ws.hidden) + static_cast<size_t>(m) * H;
                            bf16_t* row_tap = (tap_dst != nullptr) ? (tap_dst + static_cast<size_t>(m) * H) : nullptr;
                            float sum = 0.0f;
                            for (uint32_t g = wave; g < kHGroups; g += 8u) {
                                const float4 dv = restore_raw_row(vector_live(s_ctx.ws.accum), d_svh, rows, H, down_sp, m, g);
                                const uint32_t col = g * 128u + lane * 4u;
                                const uint2 rr = *reinterpret_cast<const uint2*>(row_res + col);
                                const uint16_t h0 = f32_to_bf16_rne_device(dv.x + bf16_bits_to_f32(rr.x & 0xFFFFu));
                                const uint16_t h1 = f32_to_bf16_rne_device(dv.y + bf16_bits_to_f32(rr.x >> 16u));
                                const uint16_t h2 = f32_to_bf16_rne_device(dv.z + bf16_bits_to_f32(rr.y & 0xFFFFu));
                                const uint16_t h3 = f32_to_bf16_rne_device(dv.w + bf16_bits_to_f32(rr.y >> 16u));
                                const uint2 pk = make_uint2(
                                    static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16u),
                                    static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16u));
                                *reinterpret_cast<uint2*>(row_hid + col) = pk;
                                if (row_tap != nullptr) *reinterpret_cast<uint2*>(row_tap + col) = pk;
                                *reinterpret_cast<uint2*>(smem.res + col) = pk;
                                const float f0 = bf16_bits_to_f32(h0), f1 = bf16_bits_to_f32(h1);
                                const float f2 = bf16_bits_to_f32(h2), f3 = bf16_bits_to_f32(h3);
                                sum += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
                            }
                            sum = wave_sum_f32(sum);
                            if (lane == 0u) s_wsum[wave] = sum;
                            __syncthreads();
                            float total = 0.0f;
#pragma unroll
                            for (uint32_t ww = 0u; ww < 8u; ++ww) total += s_wsum[ww];
                            const float inv = rsqrtf(total / static_cast<float>(H) + eps);
                            for (uint32_t blk = 0u; blk < kHNormCtasPerProj; ++blk) {
                                const uint32_t head = blk * kHGroupsPerCta + wave;
                                const uint32_t col = head * 128u + lane * 4u;
                                const uint2 hv = *reinterpret_cast<const uint2*>(smem.res + col);
                                const uint2 wr = *reinterpret_cast<const uint2*>(inw + col);
                                auto nm = [&](uint16_t xb, uint16_t wb) {
                                    return rounded(rounded(bf16_bits_to_f32(xb) * inv) * bf16_bits_to_f32(wb));
                                };
                                const float4 nv = {
                                    nm(hv.x & 0xFFFFu, wr.x & 0xFFFFu), nm(hv.x >> 16u, wr.x >> 16u),
                                    nm(hv.y & 0xFFFFu, wr.y & 0xFFFFu), nm(hv.y >> 16u, wr.y >> 16u)};
                                for (uint32_t proj = 0u; proj < 3u; ++proj) {
                                    rotate_raw_row(
                                        w_suh(next_l.weights[proj]),
                                        vector_live(s_ctx.ws.codes) + proj * h_codes_proj,
                                        vector_live(s_ctx.ws.scales) + proj * h_scales_proj,
                                        m, H, head, nv);
                                }
                            }
                            __syncthreads();
                        }
                    }
                    cur_in = vector_live(s_ctx.ws.hidden);
                    mega_grid_barrier_raw(s_ctx.ws.arrival, s_ctx.ws.epoch, grid_size, ++epoch);
                }
            }
        }
    }
}

template <uint32_t H, uint32_t F, uint32_t MT, bool FP8_KV>
uint32_t probe_verify_mega_grid_size() {
    static std::atomic<int> cached[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return 0u;
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev > 0 ? static_cast<uint32_t>(prev) : 0u;
    hipDeviceProp_t prop{};
    int blocks = 0;
    uint32_t grid = 0u;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        prop.cooperativeLaunch && prop.warpSize == 32 && prop.maxThreadsPerBlock >= int(kMegaThreads) &&
        ::shelf::gpu::is_rdna4_arch_name(prop.gcnArchName) &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, hunyuan_persistent_verify_kernel<H, F, MT, FP8_KV>, kMegaThreads, 0) == hipSuccess &&
        blocks > 0 && prop.multiProcessorCount > 0) {
        const uint32_t candidates[] = {128u, 96u, 64u, 48u, 32u};
        for (uint32_t c : candidates) {
            if (c >= 96u && !::shelf::gpu::supports_128_cta_megakernel(prop)) continue;
            if (::shelf::gpu::cooperative_grid_fits(prop, blocks, c)) {
                grid = c;
                break;
            }
        }
    }
    cached[dev].store(grid > 0u ? static_cast<int>(grid) : -1, std::memory_order_release);
    return grid;
}

}  // namespace

uint32_t hunyuan_megakernel_grid_size(uint32_t hidden_size, bool kv_is_fp8) {
    if (hidden_size == 2048u) {
        return kv_is_fp8 ? probe_mega_grid_size<2048u, 6144u, true>()
                         : probe_mega_grid_size<2048u, 6144u, false>();
    }
    if (hidden_size == 4096u) {
        return kv_is_fp8 ? probe_mega_grid_size<4096u, 14336u, true>()
                         : probe_mega_grid_size<4096u, 14336u, false>();
    }
    return 0u;
}

hipError_t launch_hunyuan_megakernel(const HunyuanMegakernelArgs& args_in, hipStream_t stream) {
    if (args_in.layer_count == 0u || args_in.layer_count > kHunyuanMaxLayers || !args_in.workspace)
        return hipErrorInvalidValue;
    if (!args_in.input || !args_in.output || !args_in.positions || !args_in.slots ||
        !args_in.weights || !args_in.params || !args_in.inv_freq || !args_in.error_word ||
        !args_in.table.block_tables || !args_in.table.max_sequences || !args_in.table.block_table_stride ||
        reinterpret_cast<uintptr_t>(args_in.workspace) % alignof(HunyuanMegaWorkspace) ||
        args_in.kv_is_fp8 > 1u)
        return hipErrorInvalidValue;
    const bool fp8 = args_in.kv_is_fp8 != 0u;
    const auto valid_pool = [&](const auto& kv) {
        return kv.k_pool && kv.v_pool && kv.page_tokens && kv.num_pages &&
               kv.num_attention_layers >= args_in.layer_count && kv.head_dim == 128u &&
               kv.kv_heads == args_in.hidden_size / 512u && kv.elems_per_token == args_in.hidden_size / 4u &&
               uint64_t(kv.elems_per_token) * kv.page_tokens == kv.elems_per_page &&
               uint64_t(kv.elems_per_page) * kv.num_pages == kv.elems_per_layer;
    };
    if (fp8 ? (!valid_pool(args_in.kv_fp8) || !args_in.kv_fp8.k_scale_pool || !args_in.kv_fp8.v_scale_pool)
            : !valid_pool(args_in.kv_bf16))
        return hipErrorInvalidValue;
    const uint32_t grid = hunyuan_megakernel_grid_size(args_in.hidden_size, fp8);
    if (grid == 0u) return hipErrorNotSupported;
    const hipError_t reset = hipMemsetAsync(args_in.workspace, 0, 256u, stream);
    if (reset != hipSuccess) return reset;
    HunyuanMegakernelArgs a = args_in;
    a.grid_size = grid;
    void* kargs[] = {&a};
    if (a.hidden_size == 2048u) {
        return fp8 ? hipLaunchCooperativeKernel(
                         hunyuan_persistent_decode_kernel<2048u, 6144u, true>, grid, kMegaThreads, kargs, 0, stream)
                   : hipLaunchCooperativeKernel(
                         hunyuan_persistent_decode_kernel<2048u, 6144u, false>, grid, kMegaThreads, kargs, 0, stream);
    }
    if (a.hidden_size == 4096u) {
        return fp8 ? hipLaunchCooperativeKernel(
                         hunyuan_persistent_decode_kernel<4096u, 14336u, true>, grid, kMegaThreads, kargs, 0, stream)
                   : hipLaunchCooperativeKernel(
                         hunyuan_persistent_decode_kernel<4096u, 14336u, false>, grid, kMegaThreads, kargs, 0, stream);
    }
    return hipErrorNotSupported;
}


uint32_t hunyuan_verify_megakernel_grid_size(uint32_t hidden_size, uint32_t rows, bool kv_is_fp8) {
    if (hidden_size != 2048u || rows == 0u || rows > kHunyuanVerifyMaxRows) return 0u;
    if (rows <= 16u) {
        return kv_is_fp8 ? probe_verify_mega_grid_size<2048u, 6144u, 1u, true>()
                         : probe_verify_mega_grid_size<2048u, 6144u, 1u, false>();
    }
    return kv_is_fp8 ? probe_verify_mega_grid_size<2048u, 6144u, 2u, true>()
                     : probe_verify_mega_grid_size<2048u, 6144u, 2u, false>();
}

size_t hunyuan_verify_megakernel_workspace_bytes(uint32_t hidden_size, uint32_t rows) {
    if (hidden_size != 2048u || rows == 0u || rows > kHunyuanVerifyMaxRows) return 0u;
    const uint32_t mt = rows <= 16u ? 1u : 2u;
    return make_verify_workspace_view(nullptr, 2048u, 6144u, rows, 128u, mt).total_bytes;
}

hipError_t launch_hunyuan_verify_megakernel(const HunyuanVerifyMegakernelArgs& args_in, hipStream_t stream) {
    if (args_in.hidden_size != 2048u || args_in.rows == 0u || args_in.rows > kHunyuanVerifyMaxRows ||
        args_in.layer_count == 0u || args_in.layer_count > kHunyuanMaxLayers ||
        args_in.tap_count > kHunyuanMaxTaps || !args_in.workspace)
        return hipErrorInvalidValue;
    if (!args_in.input || !args_in.output || !args_in.positions || !args_in.slots ||
        !args_in.weights || !args_in.params || !args_in.inv_freq || !args_in.error_word ||
        !args_in.table.block_tables || !args_in.table.max_sequences || !args_in.table.block_table_stride ||
        (reinterpret_cast<uintptr_t>(args_in.workspace) & 255u) != 0u ||
        args_in.kv_is_fp8 > 1u)
        return hipErrorInvalidValue;
    for (uint32_t t = 0u; t < args_in.tap_count; ++t) {
        if (!args_in.tap_outputs[t] ||
            reinterpret_cast<uintptr_t>(args_in.tap_outputs[t]) % alignof(uint2) != 0u)
            return hipErrorInvalidValue;
    }
    for (uint32_t l = 0u; l < args_in.layer_count; ++l) {
        const int8_t ti = args_in.layer_tap_index[l];
        if (ti < -1 || ti >= static_cast<int8_t>(args_in.tap_count))
            return hipErrorInvalidValue;
    }
    const bool fp8 = args_in.kv_is_fp8 != 0u;
    const auto valid_pool = [&](const auto& kv) {
        return kv.k_pool && kv.v_pool && kv.page_tokens && kv.num_pages &&
               kv.num_attention_layers >= args_in.layer_count && kv.head_dim == 128u &&
               kv.kv_heads == args_in.hidden_size / 512u && kv.elems_per_token == args_in.hidden_size / 4u &&
               uint64_t(kv.elems_per_token) * kv.page_tokens == kv.elems_per_page &&
               uint64_t(kv.elems_per_page) * kv.num_pages == kv.elems_per_layer;
    };
    if (fp8 ? (!valid_pool(args_in.kv_fp8) || !args_in.kv_fp8.k_scale_pool || !args_in.kv_fp8.v_scale_pool)
            : !valid_pool(args_in.kv_bf16))
        return hipErrorInvalidValue;
    const uint32_t grid = hunyuan_verify_megakernel_grid_size(args_in.hidden_size, args_in.rows, fp8);
    if (grid == 0u) return hipErrorNotSupported;
    const hipError_t reset = hipMemsetAsync(args_in.workspace, 0, 256u, stream);
    if (reset != hipSuccess) return reset;
    HunyuanVerifyMegakernelArgs a = args_in;
    a.grid_size = grid;
    void* kargs[] = {&a};
    if (a.rows <= 16u) {
        return fp8 ? hipLaunchCooperativeKernel(
                         hunyuan_persistent_verify_kernel<2048u, 6144u, 1u, true>,
                         grid, kMegaThreads, kargs, 0, stream)
                   : hipLaunchCooperativeKernel(
                         hunyuan_persistent_verify_kernel<2048u, 6144u, 1u, false>,
                         grid, kMegaThreads, kargs, 0, stream);
    }
    return fp8 ? hipLaunchCooperativeKernel(
                     hunyuan_persistent_verify_kernel<2048u, 6144u, 2u, true>,
                     grid, kMegaThreads, kargs, 0, stream)
               : hipLaunchCooperativeKernel(
                     hunyuan_persistent_verify_kernel<2048u, 6144u, 2u, false>,
                     grid, kMegaThreads, kargs, 0, stream);
}

hipError_t launch_hunyuan_qk_rope_norm_kv_append(const HunyuanQkRopeNormKvArgs& a, hipStream_t stream) {
    if (a.rows == 0u) return hipSuccess;
    const uint32_t total_heads = (a.mode == 1u) ? a.kv_heads : ((a.mode == 2u) ? a.q_heads : (a.q_heads + a.kv_heads));
    if (total_heads == 0u) return hipSuccess;
    const dim3 grid(total_heads, a.rows);
    if (a.kv_is_fp8 != 0u) {
        hymt_qk_rope_norm_kv_append_kernel<true><<<grid, 128, 0, stream>>>(a);
    } else {
        hymt_qk_rope_norm_kv_append_kernel<false><<<grid, 128, 0, stream>>>(a);
    }
    return hipGetLastError();
}

hipError_t launch_hunyuan_decode_layer(const HunyuanDecodeLayer& a, hipStream_t stream) {
    const uint32_t blocks = (a.qkv.k + 1023) / 1024;
    hymt_norm_rotate<<<dim3(blocks, 3), 256, 0, stream>>>(a.qkv, a.input, a.input_norm, a.eps);
    gemm(a.qkv, stream);
    hymt_attention<<<a.qkv.k / 128, 256, 0, stream>>>(a);
    gemm(a.o, stream);
    hymt_residual<<<blocks, 256, 0, stream>>>(a.o.p[0], a.input, a.residual);
    hymt_norm_rotate<<<dim3(blocks, 2), 256, 0, stream>>>(a.gate_up, a.residual, a.post_norm, a.eps);
    gemm(a.gate_up, stream);
    hymt_swiglu<<<(a.down.k + 1023) / 1024, 256, 0, stream>>>(a.gate_up, a.down.p[0]);
    gemm(a.down, stream);
    hymt_residual<<<blocks, 256, 0, stream>>>(a.down.p[0], a.residual, a.output);
    return hipGetLastError();
}

}  // namespace shelf::kernel
