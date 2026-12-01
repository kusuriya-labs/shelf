#include <shelf/models/inkling2/exl3_decode.h>
#include <shelf/kernels/fused/exl3/group_body.h>

#include <algorithm>

namespace shelf::inkling2::exl3_decode {
namespace {

using namespace shelf::kernel::exl3_detail;
using namespace shelf::kernel::exl3_detail::mul24;
using decode_ops::hidden;
using decode_ops::taps;

constexpr int gemm_threads = 128, out_waves = 8;

__device__ float value(bf16_t x) { return __uint_as_float(static_cast<unsigned>(x.data) << 16); }

__device__ bf16_t encode(float x) {
    const unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return {0x7fc0u};
    return {static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16)};
}

__device__ float bf(float x) { return value(encode(x)); }
__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float soft(float x, float cap) { return cap * tanhf(x / cap); }

__device__ float conv_channel(const bf16_t* weight, bf16_t* history, int pos, int ch, int width, int kernel, float x) {
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < taps; ++k) {
        const int lag = taps - 1 - k;
        if (lag > pos) continue;
        const float sample = lag ? value(history[(pos - lag) % gpu_ops::history_ring * width + ch]) : x;
        acc += sample * value(weight[ch * taps + k]);
    }
    history[pos % gpu_ops::history_ring * width + ch] = encode(x);
    return bf((acc + x) * rsqrtf(static_cast<float>(kernel + 1)));
}

template <bool k_major>
__global__ __launch_bounds__(gemm_threads) void inkling2_exl_gemm(Tasks tasks) {
    extern __shared__ __align__(16) std::uint8_t shared[];
    std::uint32_t tile = blockIdx.x;
    int index = 0;
    for (; index < tasks.count; ++index) {
        const std::uint32_t blocks = tasks.item[index].n / 64 * tasks.item[index].splits;
        if (tile < blocks) break;
        tile -= blocks;
    }
    if (index == tasks.count) return;
    const Task t = tasks.item[index];
    const std::uint32_t tiles = t.n / 64, nb = tile % tiles, split = tile / tiles;
    const std::uint32_t groups = t.k / 128, per_split = (groups + t.splits - 1) / t.splits, first = split * per_split;
    if (first >= groups) return;
    const std::uint32_t last = min(groups, first + per_split), active = last - first;
    const std::uint64_t expert = t.expert ? static_cast<std::uint64_t>(*t.expert) : 0;
    const std::uint16_t* suh = t.suh + expert * t.suh_stride;
    const std::uint32_t* trellis = t.trellis + expert * t.trellis_stride;
    auto* codes = reinterpret_cast<std::int8_t*>(shared);
    auto* scales = reinterpret_cast<float*>(shared + per_split * 128);
    const std::uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5u;
    for (std::uint32_t g = first + wave; g < last; g += gemm_threads / 32) {
        const std::uint32_t col = g * 128u + lane * 4u;
        const uint2 raw = *reinterpret_cast<const uint2*>(t.x + col);
        const uint2 hs = *reinterpret_cast<const uint2*>(suh + col);
        float v0 = __uint_as_float(raw.x << 16) * f16_bits_to_f32(static_cast<std::uint16_t>(hs.x & 0xffffu));
        float v1 = __uint_as_float(raw.x & 0xffff0000u) * f16_bits_to_f32(static_cast<std::uint16_t>(hs.x >> 16));
        float v2 = __uint_as_float(raw.y << 16) * f16_bits_to_f32(static_cast<std::uint16_t>(hs.y & 0xffffu));
        float v3 = __uint_as_float(raw.y & 0xffff0000u) * f16_bits_to_f32(static_cast<std::uint16_t>(hs.y >> 16));
        fwht128(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (std::uint32_t off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
        const float scale = peak / 127.0f;
        auto quantize = [&](float v) {
            const float q = scale > 0.0f ? fminf(fmaxf(rintf(v / scale), -128.0f), 127.0f) : 0.0f;
            return static_cast<std::uint32_t>(static_cast<std::int32_t>(q)) & 0xffu;
        };
        *reinterpret_cast<std::uint32_t*>(codes + (g - first) * 128u + lane * 4u) =
            quantize(v0) | (quantize(v1) << 8) | (quantize(v2) << 16) | (quantize(v3) << 24);
        if (!lane) scales[g - first] = scale;
    }
    __syncthreads();
    trellis += k_major ? static_cast<std::uint64_t>(first) * t.n * 16u : static_cast<std::uint64_t>(first) * 256u;
    float* yprime = t.partial + static_cast<std::size_t>(split) * t.n;
    if constexpr (k_major)
        group_body<4, 1, false, 4, false, true, true>(codes, scales, per_split * 128, per_split, trellis, yprime, 1,
                                                       nullptr, t.n, t.k, active, 1, nb, 0);
    else
        group_body<4, 1, true, 4, false, false, false>(codes, scales, per_split * 128, per_split, trellis, yprime, 1,
                                                        nullptr, t.n, t.k, active, 1, nb, 0);
}

// One wave per 128 output columns: sum of the splits, H128, 1/sqrt(128), svh.
__device__ void rotate_out(const Task& t, int block, int lane, float (&v)[4]) {
    const std::uint64_t expert = t.expert ? static_cast<std::uint64_t>(*t.expert) : 0;
    const int col = block * 128 + lane * 4;
    v[0] = v[1] = v[2] = v[3] = 0.f;
    // splits with first >= groups never run in inkling2_exl_gemm, so their partial rows are unwritten
    const int per_split = (static_cast<int>(t.k) / 128 + t.splits - 1) / t.splits;
    for (int z = 0; z < t.splits && z * per_split < static_cast<int>(t.k) / 128; ++z) {
        const float4 y = *reinterpret_cast<const float4*>(t.partial + static_cast<std::size_t>(z) * t.n + col);
        v[0] += y.x;
        v[1] += y.y;
        v[2] += y.z;
        v[3] += y.w;
    }
    fwht128(v[0], v[1], v[2], v[3], lane);
    const std::uint16_t* svh = t.svh + expert * t.svh_stride + col;
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = (v[j] * kInvSqrt128) * f16_bits_to_f32(svh[j]);
}

__global__ __launch_bounds__(out_waves * 32) void inkling2_exl_project(Tasks tasks) {
    int job = blockIdx.x * out_waves + threadIdx.x / 32, index = 0;
    while (index < tasks.count && job >= tasks.item[index].n / 128) job -= tasks.item[index++].n / 128;
    if (index == tasks.count) return;
    const Task& t = tasks.item[index];
    const int lane = threadIdx.x & 31;
    float v[4];
    rotate_out(t, job, lane, v);
    float4 r;
    r.x = t.cap ? soft(v[0], t.cap) : bf(v[0]);
    r.y = t.cap ? soft(v[1], t.cap) : bf(v[1]);
    r.z = t.cap ? soft(v[2], t.cap) : bf(v[2]);
    r.w = t.cap ? soft(v[3], t.cap) : bf(v[3]);
    *reinterpret_cast<float4*>(t.out + job * 128 + lane * 4) = r;
}

__global__ __launch_bounds__(out_waves * 32) void inkling2_exl_project_conv(Tasks tasks, decode_ops::Conv conv) {
    const int job = blockIdx.x * out_waves + threadIdx.x / 32, lane = threadIdx.x & 31;
    const Task& t = tasks.item[0];
    if (job >= t.n / 128) return;
    float v[4];
    rotate_out(t, job, lane, v);
    const int pos = *conv.position;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int ch = job * 128 + lane * 4 + j;
        t.out[ch] = bf(0.f + conv_channel(conv.weight, conv.history, pos, ch, hidden, conv.kernel, bf(v[j])));
    }
}

__global__ __launch_bounds__(out_waves * 32) void inkling2_exl_project_swiglu(Tasks tasks, const float* routes,
                                                                             bf16_t* active, float gate_cap,
                                                                             float up_cap) {
    const int slot = blockIdx.y, block = blockIdx.x * out_waves + threadIdx.x / 32, lane = threadIdx.x & 31;
    const Task& t = tasks.item[slot];
    if (block >= t.n / 128) return;
    float v[4];
    rotate_out(t, block, lane, v);
    const float gain = routes[slot];
    unsigned packed = 0;
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const float g = bf(v[2 * pair]), u = bf(v[2 * pair + 1]);
        packed |= static_cast<unsigned>(encode(soft(g, gate_cap) * sigmoid(g) * soft(u, up_cap) * gain).data) << (16 * pair);
    }
    *reinterpret_cast<unsigned*>(active + slot * decode_ops::intermediate + block * 64 + lane * 2) = packed;
}

__global__ __launch_bounds__(out_waves * 32) void inkling2_exl_project_combine(Tasks tasks, decode_ops::ExpertTail tail) {
    __shared__ float part[decode_ops::top_k][128];
    const int slot = threadIdx.x / 32, lane = threadIdx.x & 31;
    float v[4];
    rotate_out(tasks.item[slot], blockIdx.x, lane, v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) part[slot][lane * 4 + j] = bf(v[j]);
    __syncthreads();
    if (threadIdx.x >= 128) return;
    float sum = 0.f;
    #pragma unroll
    for (int s = 0; s < decode_ops::top_k; ++s) sum += part[s][threadIdx.x];
    const int ch = blockIdx.x * 128 + threadIdx.x;
    const float result = conv_channel(tail.conv.weight, tail.conv.history, *tail.conv.position, ch, hidden,
                                      tail.conv.kernel, bf(sum));
    tail.out[ch] = bf((tail.residual ? tail.residual[ch] : 0.f) + (tail.addend ? tail.addend[ch] : 0.f) + result);
}

int out_blocks(const Tasks& tasks) {
    int jobs = 0;
    for (int i = 0; i < tasks.count; ++i) jobs += tasks.item[i].n / 128;
    return (jobs + out_waves - 1) / out_waves;
}

}

hipError_t gemm(const Tasks& tasks, bool k_major, hipStream_t stream) {
    unsigned blocks = 0, shared = 0;
    for (int i = 0; i < tasks.count; ++i) {
        const Task& t = tasks.item[i];
        const unsigned per_split = (t.k / 128 + t.splits - 1) / t.splits;
        blocks += t.n / 64 * t.splits;
        shared = std::max(shared, per_split * 132);
    }
    if (k_major) inkling2_exl_gemm<true><<<blocks, gemm_threads, shared, stream>>>(tasks);
    else inkling2_exl_gemm<false><<<blocks, gemm_threads, shared, stream>>>(tasks);
    return hipGetLastError();
}

hipError_t project(const Tasks& tasks, hipStream_t stream) {
    inkling2_exl_project<<<out_blocks(tasks), out_waves * 32, 0, stream>>>(tasks);
    return hipGetLastError();
}

hipError_t project_conv(const Tasks& tasks, decode_ops::Conv conv, hipStream_t stream) {
    inkling2_exl_project_conv<<<out_blocks(tasks), out_waves * 32, 0, stream>>>(tasks, conv);
    return hipGetLastError();
}

hipError_t project_swiglu(const Tasks& tasks, const float* routes, bf16_t* active, float gate_cap, float up_cap,
                          hipStream_t stream) {
    const int blocks = (tasks.item[0].n / 128 + out_waves - 1) / out_waves;
    inkling2_exl_project_swiglu<<<dim3(blocks, tasks.count), out_waves * 32, 0, stream>>>(tasks, routes, active,
                                                                                         gate_cap, up_cap);
    return hipGetLastError();
}

hipError_t project_combine(const Tasks& tasks, decode_ops::ExpertTail tail, hipStream_t stream) {
    inkling2_exl_project_combine<<<tasks.item[0].n / 128, out_waves * 32, 0, stream>>>(tasks, tail);
    return hipGetLastError();
}

}
