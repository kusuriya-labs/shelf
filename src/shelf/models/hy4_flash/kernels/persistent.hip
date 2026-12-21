#include <shelf/models/hy4_flash/kernels/persistent.h>
#include <shelf/kernels/fused/exl3/group_body.h>

namespace shelf::hy4 {
namespace {
using namespace shelf::kernel::exl3_detail;
using namespace shelf::kernel::exl3_detail::mul24;

__device__ __forceinline__ void quantize(float4 v, int8_t *codes, float *scales, int group) {
    const int lane = threadIdx.x & 31;
    fwht128(v.x, v.y, v.z, v.w, lane);
    v.x *= kInvSqrt128;
    v.y *= kInvSqrt128;
    v.z *= kInvSqrt128;
    v.w *= kInvSqrt128;
    float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int d = 16; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    const float scale = peak / 127.f;
    if (!lane)
        scales[group] = scale;
    auto q = [=](float x) { return scale ? uint32_t(uint8_t(int8_t(rintf(x / scale)))) : 0u; };
    reinterpret_cast<uint32_t *>(codes)[group * 32 + lane] = q(v.x) | q(v.y) << 8 | q(v.z) << 16 | q(v.w) << 24;
}

template<int K>
__device__ __forceinline__ void prepare(const uint16_t *x, Hy4ExpertProjection m, int8_t *codes, float *scales) {
    for (int g = threadIdx.x / 32; g < K / 128; g += 8) {
        const int c = g * 128 + (threadIdx.x & 31) * 4;
        auto read = [&](int i) { return bf16_bits_to_f32(x[c + i]) * f16_bits_to_f32(m.suh[c + i]); };
        quantize({read(0), read(1), read(2), read(3)}, codes, scales, g);
    }
    __syncthreads();
}

template<int Bits>
__device__ __forceinline__ void gemm(const int8_t *codes, const float *scales, const uint32_t *w,
                                     float *partial, int groups, int n) {
    group_body<Bits, 1, false, 8, false, true>(codes, scales, groups * 128, groups, w, partial, 1, nullptr,
                                                n, groups * 128, groups, 1, 0, 0);
}

template<int K, int N, int Splits, bool Allow5 = false>
__device__ __forceinline__ float4 project(const int8_t *codes, const float *scales, Hy4ExpertProjection m,
                                          float *partial, int tile) {
    const int c = tile * 128 + (threadIdx.x & 31) * 4;
    constexpr int groups = K / (128 * Splits);
    float4 v{};
    for (int s = 0; s < Splits; ++s) {
        int g = s * groups;
        const uint32_t *w = m.trellis + (size_t(g) * 4 * N + tile * 64) * m.bits;
        if (m.bits == 3)
            gemm<3>(codes + g * 128, scales + g, w, partial, groups, N);
        else if constexpr (Allow5) {
            if (m.bits == 5)
                gemm<5>(codes + g * 128, scales + g, w, partial, groups, N);
            else
                gemm<4>(codes + g * 128, scales + g, w, partial, groups, N);
        } else {
            gemm<4>(codes + g * 128, scales + g, w, partial, groups, N);
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            float4 p = reinterpret_cast<const float4 *>(partial)[threadIdx.x];
            if (!s)
                v = p;
            else {
                v.x += p.x;
                v.y += p.y;
                v.z += p.z;
                v.w += p.w;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x < 32) {
        fwht128(v.x, v.y, v.z, v.w, threadIdx.x);
        auto out = [&](float a, int i) { return round_bf16(a * kInvSqrt128 * f16_bits_to_f32(m.svh[c + i])); };
        v = {out(v.x, 0), out(v.y, 1), out(v.z, 2), out(v.w, 3)};
    }
    return v;
}

__global__ __launch_bounds__(256) void hy4_persistent_gate_up(const uint16_t *x, const uint16_t *latent,
                                                              const Hy4ExpertProjection *experts,
                                                              Hy4SharedExpert shared, Hy4PersistentWork *work) {
    __shared__ __align__(16) int8_t codes[3072];
    __shared__ float scales[24];
    __shared__ __align__(16) float partial[128];
    for (int task = blockIdx.x; task < 17 * 12; task += gridDim.x) {
        int slot = task < 12 ? 16 : task / 12 - 1, tile = task % 12;
        bool routed = slot != 16;
        auto m = routed ? experts + 3 * work->routes[slot].expert : nullptr;
        auto gate = routed ? m[0] : shared.gate, up = routed ? m[1] : shared.up;
        auto run = [&](Hy4ExpertProjection proj) {
            if (routed) {
                prepare<1536>(latent, proj, codes, scales);
                return project<1536, 1536, 1>(codes, scales, proj, partial, tile);
            }
            prepare<3072>(x, proj, codes, scales);
            return project<3072, 1536, 8, true>(codes, scales, proj, partial, tile);
        };
        float4 g = run(gate);
        float4 u = run(up);
        if (threadIdx.x < 32) {
            const auto suh = (routed ? m[2].suh : shared.down.suh) + tile * 128 + threadIdx.x * 4;
            auto activation = [&](float a, float b, int i) {
                if (routed) {
                    a = fminf(a, 10.f);
                    b = fminf(10.f, fmaxf(-10.f, b));
                }
                return round_bf16(round_bf16(a / (1.f + expf(-a))) * b) * f16_bits_to_f32(suh[i]);
            };
            quantize({activation(g.x, u.x, 0), activation(g.y, u.y, 1), activation(g.z, u.z, 2),
                      activation(g.w, u.w, 3)}, work->codes[slot], work->scales[slot], tile);
        }
    }
}

__global__ __launch_bounds__(256) void hy4_persistent_down(const Hy4ExpertProjection *experts, Hy4ExpertProjection shared,
                                                           Hy4PersistentWork *work, uint16_t *local) {
    __shared__ __align__(16) float partial[128];
    for (int task = blockIdx.x; task < 18 * 12; task += gridDim.x) {
        bool routed = task >= 24;
        int slot = routed ? (task - 24) / 12 : 16, tile = routed ? task % 12 : task;
        auto m = routed ? experts[3 * work->routes[slot].expert + 2] : shared;
        float4 v = routed ? project<1536, 1536, 1>(work->codes[slot], work->scales[slot], m, partial, tile)
                          : project<1536, 3072, 4, true>(work->codes[slot], work->scales[slot], m, partial, tile);
        if (threadIdx.x < 32) {
            int c = tile * 128 + threadIdx.x * 4;
            uint16_t *dst = (routed ? work->values[slot] : local) + c;
            dst[0] = f32_to_bf16_rne_device(v.x);
            dst[1] = f32_to_bf16_rne_device(v.y);
            dst[2] = f32_to_bf16_rne_device(v.z);
            dst[3] = f32_to_bf16_rne_device(v.w);
        }
    }
}

__global__ void hy4_persistent_weighted(const Hy4PersistentWork *work, uint16_t *result) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
    for (int j = 0; j < 16; ++j) {
        float term = round_bf16(work->routes[j].weight * bf16_bits_to_f32(work->values[j][c]));
        sum = round_bf16(sum + term);
    }
    result[c] = f32_to_bf16_rne_device(sum);
}
}

hipError_t persistent_experts(const uint16_t *input, const uint16_t *latent, const Hy4ExpertProjection *experts,
                              Hy4SharedExpert shared, Hy4PersistentWork *work, uint16_t *routed_output,
                              uint16_t *shared_output, hipStream_t stream) {
    auto shared_ok = [](const Hy4ExpertProjection &p, int k, int n) {
        return p.suh && p.svh && p.trellis && (p.bits == 3 || p.bits == 4 || p.bits == 5) && p.k == k && p.n == n;
    };
    if (!input || !latent || !experts || !work || !routed_output || !shared_output ||
        !shared_ok(shared.gate, 3072, 1536) || !shared_ok(shared.up, 3072, 1536) ||
        !shared_ok(shared.down, 1536, 3072))
        return hipErrorInvalidValue;
    hy4_persistent_gate_up<<<192, 256, 0, stream>>>(input, latent, experts, shared, work);
    auto status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    hy4_persistent_down<<<192, 256, 0, stream>>>(experts, shared.down, work, shared_output);
    status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    hy4_persistent_weighted<<<12, 128, 0, stream>>>(work, routed_output);
    return hipGetLastError();
}
}
