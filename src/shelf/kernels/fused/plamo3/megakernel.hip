#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/kernels/fused/plamo3/megakernel.h>
#include <shelf/kernels/fused/exl3/group_body.h>

#include <atomic>
#include <cfloat>
#include <cstring>

namespace shelf::kernel {
namespace {

using namespace exl3_detail;
using namespace exl3_detail::mul24;

constexpr uint32_t kGrid = 64;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kHidden = 2560;
constexpr uint32_t kQuery = 3072;
constexpr uint32_t kKv = 512;
constexpr uint32_t kInter = 10240;
constexpr uint32_t kProjN[] = {kQuery, kKv, kKv, kHidden, kInter, kInter, kHidden};
constexpr uint32_t kProjK[] = {kHidden, kHidden, kHidden, kQuery, kHidden, kHidden, kInter};
constexpr uint32_t kAccum = 65536;

template<class T> __device__ __forceinline__ T vector_live(T value) {
    asm volatile("" : "+v"(value));
    return value;
}

struct alignas(256) Workspace {
    uint32_t arrival;
    uint32_t epoch;
    bf16_t hidden[kHidden];
    bf16_t norm[kHidden];
    bf16_t residual[kHidden];
    bf16_t dense[kHidden];
    bf16_t q[kQuery];
    bf16_t k[kKv];
    bf16_t v[kKv];
    bf16_t q_rot[kQuery];
    bf16_t context[kQuery];
    bf16_t gate[kInter];
    bf16_t up[kInter];
    alignas(16) int8_t codes[3][kInter];
    alignas(16) float scales[3][kInter / 128];
    alignas(16) float accum[kAccum];
};
static_assert(sizeof(Workspace) <= kPlamo3MegakernelWorkspaceBytes);

__device__ __forceinline__ void grid_barrier(Workspace& w, uint32_t epoch) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t old = __scoped_atomic_fetch_add(
            &w.arrival, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (old == epoch * kGrid - 1u) {
            __scoped_atomic_store_n(&w.epoch, epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(&w.epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < epoch)
                __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

__device__ __forceinline__ float load(const bf16_t* ptr, uint32_t i) {
    return bf16_to_f32(ptr[i]);
}

__device__ __forceinline__ bf16_t rounded(float x) {
    return bf16_t{f32_to_bf16_rne_device(x)};
}

__device__ __forceinline__ float round_float(float x) {
    return bf16_to_f32(rounded(x));
}

__device__ __forceinline__ float inverse_rms(
    const bf16_t* in, float eps, uint32_t threads, float* partial) {
    const uint32_t t = threadIdx.x;
    if (t < threads) {
        float sum = 0.0f;
        for (uint32_t i = t; i < kHidden; i += threads) {
            const float x = load(in, i);
            sum += x * x;
        }
        partial[t] = sum;
    }
    __syncthreads();
    for (uint32_t s = threads / 2; s; s >>= 1) {
        if (t < s) partial[t] += partial[t + s];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / static_cast<float>(kHidden) + eps);
    __syncthreads();
    return inv;
}

__device__ __forceinline__ void norm_row(
    const bf16_t* in, const bf16_t* param, bf16_t* dst, float eps,
    float offset, uint32_t threads, float* partial, const bf16_t* residual = nullptr) {
    const float inv = inverse_rms(in, eps, threads, partial);
    for (uint32_t i = threadIdx.x; i < kHidden; i += kThreads) {
        const bf16_t n = rounded(round_float(load(in, i) * inv) *
                                 round_float(offset + load(param, i)));
        dst[i] = residual == nullptr ? n : rounded(bf16_to_f32(n) + load(residual, i));
    }
}

struct Projection {
    const uint16_t* trellis;
    const uint16_t* suh;
    const uint16_t* svh;
    uint32_t k;
    uint32_t n;
    uint32_t bits;
    uint32_t splits;
};

__device__ __forceinline__ Projection projection(
    const Plamo3MegakernelArgs& a, const Plamo3Layer& l, uint32_t p) {
    const auto& w = a.weights[l.weights[p]];
    return {static_cast<const uint16_t*>(w.payload.exl3.codes),
            static_cast<const uint16_t*>(w.payload.exl3.suh),
            static_cast<const uint16_t*>(w.payload.exl3.svh), kProjK[p], kProjN[p], l.bits[p],
            l.splits[p]};
}

__device__ __forceinline__ void rotate_in(
    const Projection& p, const bf16_t* in, const bf16_t* up, int8_t* codes,
    float* scales, uint32_t g, float* shared, float* peaks) {
    const uint32_t t = threadIdx.x & 127u;
    const uint32_t group = g + (threadIdx.x >> 7);
    const uint32_t col = group * 128u + t;
    const bool valid = group < p.k / 128u;
    float v = 0.f;
    if (valid) {
        v = load(in, col);
        if (up != nullptr)
            v = round_float(round_float(v / (1.0f + __expf(-v))) * load(up, col));
        v *= f16_bits_to_f32(p.suh[col]);
    }
    v = fwht128_smem(v, shared + (threadIdx.x & 128u), t) * kInvSqrt128;
    float peak = fabsf(v);
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        peak = fmaxf(peak, __shfl_xor(peak, off, 32));
    if ((t & 31u) == 0u) peaks[threadIdx.x >> 5u] = peak;
    __syncthreads();
    const float* four = peaks + ((threadIdx.x >> 7u) * 4u);
    peak = fmaxf(fmaxf(four[0], four[1]), fmaxf(four[2], four[3]));
    const float scale = peak / 127.0f;
    if (valid) {
        const float q = scale > 0.f ? fminf(fmaxf(rintf(v / scale), -128.f), 127.f) : 0.f;
        codes[col] = static_cast<int8_t>(static_cast<int32_t>(q));
        if (t == 0) scales[group] = scale;
    }
    __syncthreads();
}

__device__ __forceinline__ void gemm(
    const Projection& p, const int8_t* codes, const float* scales, float* tmp,
    uint32_t task) {
    const uint32_t tiles = p.n / 128u;
    const uint32_t per_split = (p.k / 128u + p.splits - 1u) / p.splits;
    const uint32_t z = task / tiles;
    const uint32_t x = task % tiles;
    const auto* trellis = reinterpret_cast<const uint32_t*>(p.trellis);
    if (p.bits == 4u)
        group_body<4, 1, true, 8, false, false, true>(codes, scales, p.k, p.k / 128u,
            trellis, tmp, 1, nullptr, p.n, p.k, per_split, 1, x, z);
    else
        group_body<5, 1, true, 8>(codes, scales, p.k, p.k / 128u,
            trellis, tmp, 1, nullptr, p.n, p.k, per_split, 1, x, z);
}

__device__ __forceinline__ void rotate_out(
    const Projection& p, const float* tmp, bf16_t* out, uint32_t group) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = group * 128u + lane * 4u;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    for (uint32_t split = 0; split < p.splits; ++split) {
        const float4 y = *reinterpret_cast<const float4*>(tmp + split * p.n + col);
        v0 += y.x;
        v1 += y.y;
        v2 += y.z;
        v3 += y.w;
    }
    fwht128(v0, v1, v2, v3, lane);
    const uint2 packed{
        uint32_t(f32_to_bf16_rne_device((v0 * kInvSqrt128) * f16_bits_to_f32(p.svh[col]))) |
            (uint32_t(f32_to_bf16_rne_device((v1 * kInvSqrt128) * f16_bits_to_f32(p.svh[col + 1]))) << 16u),
        uint32_t(f32_to_bf16_rne_device((v2 * kInvSqrt128) * f16_bits_to_f32(p.svh[col + 2]))) |
            (uint32_t(f32_to_bf16_rne_device((v3 * kInvSqrt128) * f16_bits_to_f32(p.svh[col + 3]))) << 16u)};
    *reinterpret_cast<uint2*>(out + col) = packed;
}

__device__ __forceinline__ bf16_t head_norm(const bf16_t* x, const bf16_t* param,
                                          uint32_t i, float inv) {
    return rounded(round_float(load(x, i) * inv) * round_float(1.0f + load(param, i)));
}

__device__ __forceinline__ void norm_rope(
    const bf16_t* x, const bf16_t* param, bf16_t* y, float eps,
    const double* rope, float factor, uint32_t pos) {
    const uint32_t t = threadIdx.x;
    if (t >= 64u) return;
    float sum = 0.f;
    if ((t & 31u) == 0u) {
        for (uint32_t i = 0; i < 128u; ++i) {
            const float v = load(x, i);
            sum += v * v;
        }
    }
    const float inv = rsqrtf(__shfl(sum, 0, 32) / 128.0f + eps);
    const float a = bf16_to_f32(head_norm(x, param, t, inv));
    const float b = bf16_to_f32(head_norm(x, param, t + 64u, inv));
    const float angle = static_cast<float>(pos) * static_cast<float>(rope[t]);
    const float c = round_float(round_float(cosf(angle)) * factor);
    const float s = round_float(round_float(sinf(angle)) * factor);
    y[t] = rounded(round_float(a * c) - round_float(b * s));
    y[t + 64u] = rounded(round_float(b * c) + round_float(a * s));
}

__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
    for (uint32_t s = 16; s; s >>= 1) x += __shfl_xor(x, s, 32);
    return x;
}

__device__ __forceinline__ void attention(
    const state::PagedKVPoolBF16View& kv, const uint32_t* table, uint32_t layer,
    uint32_t pos, uint32_t qh, const bf16_t* q, bf16_t* out, uint32_t* error_word,
    float* partial, float* sums, float* peaks) {
    const uint32_t t = threadIdx.x;
    const uint32_t wave = t >> 5;
    const uint32_t lane = t & 31u;
    const uint32_t h = qh / 6u;
    float qr[4];
    float acc[4]{};
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) qr[j] = load(q, qh * 128u + lane + 32u * j);
    float peak = -FLT_MAX;
    float sum = 0.f;
    for (uint32_t start = 0; start <= pos; start += kv.page_tokens) {
        const uint32_t page = table[start / kv.page_tokens];
        if (page >= kv.num_pages) {
            if (t == 0) atomicOr(error_word, 1u);
            break;
        }
        const uint32_t end = min(pos + 1u - start, kv.page_tokens);
        const uint64_t base = uint64_t(layer) * kv.elems_per_layer +
                              uint64_t(page) * kv.elems_per_page + h * 128u + lane;
        for (uint32_t off = wave; off < end; off += 8u) {
            const auto* kp = kv.k_pool + base + off * kv.elems_per_token;
            const auto* vp = kv.v_pool + base + off * kv.elems_per_token;
            float d = 0.f;
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j) d += qr[j] * load(kp, j * 32u);
            const float score = wave_sum(d) * 0.0883883461356163f;
            const float next = fmaxf(peak, score);
            const float alpha = __expf(peak - next);
            const float weight = __expf(score - next);
            sum = sum * alpha + weight;
            peak = next;
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j)
                acc[j] = acc[j] * alpha + weight * load(vp, j * 32u);
        }
    }
    if (lane == 0u) {
        sums[wave] = sum;
        peaks[wave] = peak;
    }
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) partial[wave * 128u + lane + 32u * j] = acc[j];
    __syncthreads();
    if (t < 128u) {
        float max_peak = lane < 8u ? peaks[lane] : -FLT_MAX;
#pragma unroll
        for (uint32_t s = 16; s; s >>= 1) max_peak = fmaxf(max_peak, __shfl_xor(max_peak, s, 32));
        float total_w = 0.f, total_v = 0.f;
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            const float w = __expf(peaks[i] - max_peak);
            total_w += sums[i] * w;
            total_v += partial[i * 128u + t] * w;
        }
        out[qh * 128u + t] = rounded(total_w > 0.f ? total_v / total_w : 0.f);
    }
    __syncthreads();
}

__global__ __launch_bounds__(kThreads) void plamo3_persistent_decode(Plamo3MegakernelArgs a) {
    auto& w = *vector_live(static_cast<Workspace*>(a.workspace));
    const uint32_t b = vector_live(blockIdx.x), t = vector_live(threadIdx.x);
    const uint32_t pos = vector_live(*a.positions), slot = *a.slots;
    if (slot >= a.table.max_sequences || pos >= kPlamo3MaxVisible ||
        pos / a.kv.page_tokens >= a.table.block_table_stride) {
        if (b == 0 && t == 0) atomicOr(a.error_word, 1u);
        return;
    }
    const auto* table = vector_live(a.table.block_tables + size_t(slot) * a.table.block_table_stride);
    const uint32_t page = vector_live(table[pos / a.kv.page_tokens]);
    if (page >= a.kv.num_pages) {
        if (b == 0 && t == 0) atomicOr(a.error_word, 1u);
        return;
    }

    __shared__ float shared[8 * 128];
    __shared__ float peaks[8], sums[8];
    uint32_t epoch = 0;
    const bf16_t* in = vector_live(a.input);
    const auto* params = vector_live(a.params);
    const float eps = vector_live(a.eps);
    auto* k_pool = vector_live(a.kv.k_pool);
    auto* v_pool = vector_live(a.kv.v_pool);
    const uint32_t layer_count = vector_live(a.layer_count);
    for (uint32_t layer = 0; layer < layer_count; ++layer) {
        const auto& l = a.layers[layer];
        auto norm_param = [&](uint32_t op) { return static_cast<const bf16_t*>(params[l.params[op]].device_ptr); };
        if (b == 0) {
            const bool grouped = l.bits[PlamoQ] == l.bits[PlamoK] && l.bits[PlamoQ] == l.bits[PlamoV];
            norm_row(in, norm_param(PlamoPreMixer), w.norm, eps, 1.0f, grouped ? 128u : 256u, shared);
        }
        grid_barrier(w, ++epoch);

#pragma nounroll
        for (uint32_t stage = 0u; stage < 4u; ++stage) {
            const uint32_t first = stage == 0 ? PlamoQ : stage == 1 ? PlamoO :
                                   stage == 2 ? PlamoGate : PlamoDown;
            const uint32_t count = stage == 0 ? 3u : stage == 2 ? 2u : 1u;
            const uint32_t groups = kProjK[first] / 256u;
            if (b < groups * count) {
                const uint32_t p = b / groups;
                const bf16_t* x = stage == 1 ? w.context : w.norm;
                const bf16_t* product_up = nullptr;
                if (stage == 3) {
                    const uint32_t g = b * 2u + (t >> 5u);
                    if ((t >> 5u) < 2u) {
                        rotate_out(projection(a, l, PlamoGate), w.accum, w.gate, g);
                        rotate_out(projection(a, l, PlamoUp),
                                   w.accum + kInter * l.splits[PlamoGate], w.up, g);
                    }
                    __syncthreads();
                    x = w.gate;
                    product_up = w.up;
                }
                rotate_in(projection(a, l, first + p), x, product_up, w.codes[p], w.scales[p],
                          2u * (b % groups), shared, peaks);
            }
            grid_barrier(w, ++epoch);

            uint32_t task_base = 0, accum_base = 0;
#pragma nounroll
            for (uint32_t p = 0; p < count; ++p) {
                const auto pr = projection(a, l, first + p);
                const uint32_t end = task_base + pr.n / 128u * pr.splits;
                for (uint32_t task = b + (task_base & ~(kGrid - 1u)); task < end; task += kGrid)
                    if (task >= task_base)
                        gemm(pr, w.codes[p], w.scales[p], w.accum + accum_base, task - task_base);
                task_base = end;
                accum_base += pr.n * pr.splits;
            }
            grid_barrier(w, ++epoch);

            if (stage == 0) {
                if (b < 32u) {
                    const uint32_t p = b < 24u ? PlamoQ : b < 28u ? PlamoK : PlamoV;
                    const uint32_t g = b < 24u ? b : b < 28u ? b - 24u : b - 28u;
                    const uint32_t off = p == PlamoQ ? 0u :
                        kQuery * l.splits[PlamoQ] + (p == PlamoV ? kKv * l.splits[PlamoK] : 0u);
                    auto* raw = p == PlamoQ ? w.q : p == PlamoK ? w.k : w.v;
                    const uint64_t kv_offset = uint64_t(layer) * a.kv.elems_per_layer +
                        uint64_t(page) * a.kv.elems_per_page + (pos % a.kv.page_tokens) * a.kv.elems_per_token;
                    if (t < 32u) rotate_out(projection(a, l, p), w.accum + off, raw, g);
                    __syncthreads();
                    if (p == PlamoQ)
                        norm_rope(raw + g * 128u, norm_param(PlamoQNorm), w.q_rot + g * 128u,
                                  eps, l.rope, l.rope_scale, pos);
                    else if (p == PlamoK)
                        norm_rope(raw + g * 128u, norm_param(PlamoKNorm),
                                  k_pool + kv_offset + g * 128u,
                                  eps, l.rope, l.rope_scale, pos);
                    else if (t < 128u)
                        v_pool[kv_offset + g * 128u + t] = raw[g * 128u + t];
                }
                grid_barrier(w, ++epoch);
                if (b < 24u) {
                    auto kv = a.kv;
                    kv.k_pool = k_pool;
                    kv.v_pool = v_pool;
                    attention(kv, table, layer, pos, b, w.q_rot, w.context, a.error_word, shared, sums, peaks);
                }
                grid_barrier(w, ++epoch);
            } else if (stage == 1 || stage == 3) {
                const auto p = projection(a, l, first);
                const uint32_t g = b * 8u + (t >> 5u);
                if (g < p.n / 128u) rotate_out(p, w.accum, w.dense, g);
                grid_barrier(w, ++epoch);

                if (b == 0) {
                    if (stage == 1) {
                        norm_row(w.dense, norm_param(PlamoPostMixer), w.residual, eps, 0.2f, 256, shared, in);
                        __syncthreads();
                        const bool grouped = l.bits[PlamoGate] == l.bits[PlamoUp];
                        norm_row(w.residual, norm_param(PlamoPreMlp), w.norm, eps, 1.0f,
                                 grouped ? 128u : 256u, shared);
                    } else {
                        norm_row(w.dense, norm_param(PlamoPostMlp),
                                 layer + 1u == layer_count ? a.output : w.hidden,
                                 eps, 0.08944272249999159f, 256, shared, w.residual);
                    }
                }
                grid_barrier(w, ++epoch);
            }
        }
        in = w.hidden;
    }
}

}

bool plamo3_megakernel_supported() {
    static std::atomic<int> cached[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev > 0;
    hipDeviceProp_t prop{};
    int blocks = 0;
    const bool ok = hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        ::shelf::gpu::is_rdna4_arch_name(prop.gcnArchName) &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, plamo3_persistent_decode, kThreads, 0) == hipSuccess &&
        ::shelf::gpu::cooperative_grid_fits(prop, blocks, kGrid);
    cached[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

hipError_t launch_plamo3_megakernel(const Plamo3MegakernelArgs& a, hipStream_t stream) {
    if (a.layer_count == 0 || a.layer_count > kPlamo3MaxLayers || !a.workspace)
        return hipErrorInvalidValue;
    if (!plamo3_megakernel_supported()) return hipErrorNotSupported;
    const hipError_t reset = hipMemsetAsync(a.workspace, 0, 2u * sizeof(uint32_t), stream);
    if (reset != hipSuccess) return reset;
    void* args[] = {const_cast<Plamo3MegakernelArgs*>(&a)};
    return hipLaunchCooperativeKernel(plamo3_persistent_decode, kGrid, kThreads, args, 0, stream);
}

}
