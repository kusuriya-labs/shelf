#include <shelf/kernels/fused/hunyuan_dense/decode.h>
#include <shelf/kernels/fused/exl3/group_body.h>

#include <cfloat>

namespace shelf::kernel {
namespace {
using namespace exl3_detail::mul24;

__device__ __forceinline__ float rounded(float v) { return round_bf16(v); }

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

__device__ __forceinline__ void rotate(const PlamoExl3Projection& p, uint32_t head, float4 v) {
    const uint32_t lane = threadIdx.x & 31u, col = head * 128u + lane * 4u;
    v.x *= f16_bits_to_f32(p.suh[col]);
    v.y *= f16_bits_to_f32(p.suh[col + 1]);
    v.z *= f16_bits_to_f32(p.suh[col + 2]);
    v.w *= f16_bits_to_f32(p.suh[col + 3]);
    asm("" : "+v"(v.x), "+v"(v.y), "+v"(v.z), "+v"(v.w));
    exl3_detail::fwht128(v.x, v.y, v.z, v.w, lane);
    v.x *= kInvSqrt128;
    v.y *= kInvSqrt128;
    v.z *= kInvSqrt128;
    v.w *= kInvSqrt128;
    float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (uint32_t s = 16; s; s >>= 1)
        peak = fmaxf(peak, __shfl_xor(peak, s));
    const float scale = peak / 127.f;
    auto code = [=](float x) -> uint32_t {
        return scale > 0 ? static_cast<uint32_t>(static_cast<int>(
                               fminf(127.f, fmaxf(-128.f, rintf(__fdiv_rn(x, scale)))))) &
                               255u
                         : 0u;
    };
    *reinterpret_cast<uint32_t*>(p.codes + col) =
        code(v.x) | code(v.y) << 8 | code(v.z) << 16 | code(v.w) << 24;
    if (!lane)
        p.scales[head] = scale;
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

__global__ __launch_bounds__(128) void hymt_gemm(PlamoExl3ProjectionGroup g) {
    uint32_t tile = blockIdx.x;
    for (uint32_t i = 0; i < g.count; ++i) {
        const auto& p = g.p[i];
        const uint32_t blocks = p.n / 64, total = blocks * p.splits;
        if (tile < total) {
            group_body<4, 1>(p.codes, p.scales, g.k, g.k / 128,
                             reinterpret_cast<const uint32_t*>(p.trellis), p.yprime, 1, nullptr, p.n,
                             g.k, (g.k / 128 + p.splits - 1) / p.splits, 1, tile % blocks,
                             tile / blocks);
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
}
