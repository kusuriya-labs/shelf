#include <shelf/kernels/fused/tp_combine.h>
#include <shelf/kernels/optimized/detail/rmsnorm_device.h>

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace shelf::kernel {
namespace {

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kMaxBlocks = 1024u;

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return 0x7FC0u;
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    u += bias;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ void load8(const uint16_t* p, float out[8]) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        out[j] = bf16_to_f32(
            static_cast<uint16_t>((w[j >> 1u] >> (16u * (j & 1u))) & 0xFFFFu));
    }
}

__device__ __forceinline__ void add8(const uint16_t* p, float acc[8]) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        acc[j] += bf16_to_f32(
            static_cast<uint16_t>((w[j >> 1u] >> (16u * (j & 1u))) & 0xFFFFu));
    }
}

__device__ __forceinline__ void store8(uint16_t* p, const float v[8]) {
    uint4 out;
    uint32_t* w = reinterpret_cast<uint32_t*>(&out);
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        w[j] = static_cast<uint32_t>(f32_to_bf16(v[2u * j])) |
               (static_cast<uint32_t>(f32_to_bf16(v[2u * j + 1u])) << 16u);
    }
    *reinterpret_cast<uint4*>(p) = out;
}

__device__ __forceinline__ uint64_t pack4_bf16(detail::RmsF32x4 v) {
    const uint32_t lo = static_cast<uint32_t>(f32_to_bf16(v.x0)) |
                        (static_cast<uint32_t>(f32_to_bf16(v.x1)) << 16u);
    const uint32_t hi = static_cast<uint32_t>(f32_to_bf16(v.x2)) |
                        (static_cast<uint32_t>(f32_to_bf16(v.x3)) << 16u);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
}

__device__ __forceinline__ detail::RmsF32x4 unpack4_bf16(uint64_t packed) {
    const uint32_t lo = static_cast<uint32_t>(packed & 0xFFFFFFFFu);
    const uint32_t hi = static_cast<uint32_t>(packed >> 32u);
    detail::RmsF32x4 r;
    r.x0 = bf16_to_f32(static_cast<uint16_t>(lo & 0xFFFFu));
    r.x1 = bf16_to_f32(static_cast<uint16_t>(lo >> 16u));
    r.x2 = bf16_to_f32(static_cast<uint16_t>(hi & 0xFFFFu));
    r.x3 = bf16_to_f32(static_cast<uint16_t>(hi >> 16u));
    return r;
}

__device__ __forceinline__ detail::RmsF32x4 sum4_bf16(
    const uint16_t* own, const uint16_t* const* peers, uint32_t peer_count,
    uint32_t self_rank, uint64_t offset) {
    const uint32_t total = peer_count + 1u;
    uint32_t p = 0u;
    const uint16_t* first = (self_rank == 0u) ? own : peers[p++];
    detail::RmsF32x4 acc =
        detail::rms_load_bf16_x4(reinterpret_cast<const detail::bf16*>(first + offset));
    for (uint32_t r = 1u; r < total; ++r) {
        const uint16_t* src = (r == self_rank) ? own : peers[p++];
        const detail::RmsF32x4 v =
            detail::rms_load_bf16_x4(reinterpret_cast<const detail::bf16*>(src + offset));
        acc.x0 += v.x0;
        acc.x1 += v.x1;
        acc.x2 += v.x2;
        acc.x3 += v.x3;
    }
    return acc;
}

__device__ __forceinline__ void sum8(const uint16_t* own,
                                     const uint16_t* const* peers, uint32_t peer_count,
                                     uint32_t self_rank, uint64_t offset, float acc[8]) {
    const uint32_t total = peer_count + 1u;
    uint32_t p = 0u;
    const uint16_t* first = (self_rank == 0u) ? own : peers[p++];
    load8(first + offset, acc);
    for (uint32_t r = 1u; r < total; ++r) {
        const uint16_t* src = (r == self_rank) ? own : peers[p++];
        add8(src + offset, acc);
    }
}

__global__ __launch_bounds__(kThreads) void tp_sum_residual_bf16_kernel(
    TpSumResidualArgs args) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const bool vectorized = ((
        reinterpret_cast<uintptr_t>(args.own) |
        reinterpret_cast<uintptr_t>(args.out) |
        reinterpret_cast<uintptr_t>(args.residual)) & 15u) == 0u &&
                            (args.features & 7u) == 0u && (args.combine_stride & 7u) == 0u &&
                            (args.residual_stride & 7u) == 0u &&
                            (args.output_stride & 7u) == 0u;
    if (vectorized) {
        const uint64_t per_row = args.features >> 3u;
        const uint64_t vectors = args.rows * per_row;
        for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             v < vectors; v += stride) {
            const uint64_t row = v / per_row;
            const uint64_t col = (v - row * per_row) << 3u;
            float acc[8];
            const uint64_t offset = row * args.combine_stride + col;
            sum8(static_cast<const uint16_t*>(args.own),
                 reinterpret_cast<const uint16_t* const*>(args.peers), args.peer_count,
                 args.self_rank, offset, acc);
            add8(static_cast<const uint16_t*>(args.residual) +
                     row * args.residual_stride + col,
                 acc);
            store8(static_cast<uint16_t*>(args.out) + row * args.output_stride + col, acc);
        }
        return;
    }
    const uint64_t total = args.rows * args.features;
    const uint32_t ranks = args.peer_count + 1u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const uint64_t row = i / args.features;
        const uint64_t col = i - row * args.features;
        float value = 0.0f;
        uint32_t p = 0u;
        for (uint32_t r = 0u; r < ranks; ++r) {
            const uint16_t* src = (r == args.self_rank)
                ? static_cast<const uint16_t*>(args.own)
                : reinterpret_cast<const uint16_t* const*>(args.peers)[p++];
            value += bf16_to_f32(src[row * args.combine_stride + col]);
        }
        value += bf16_to_f32(
            static_cast<const uint16_t*>(args.residual)[row * args.residual_stride + col]);
        static_cast<uint16_t*>(args.out)[row * args.output_stride + col] =
            f32_to_bf16(value);
    }
}

__global__ __launch_bounds__(kThreads) void tp_sum_hyper_apply_bf16_kernel(
    TpSumHyperApplyArgs args) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const bool vectorized = ((
        reinterpret_cast<uintptr_t>(args.own) |
        reinterpret_cast<uintptr_t>(args.out) |
        reinterpret_cast<uintptr_t>(args.raw)) & 15u) == 0u &&
                            (args.hidden & 7u) == 0u && (args.combine_stride & 7u) == 0u &&
                            (args.raw_stride & 7u) == 0u &&
                            (args.output_stride & 7u) == 0u;
    if (vectorized) {
        const uint64_t per_row = args.hidden >> 3u;
        const uint64_t vectors = args.rows * per_row;
        for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             v < vectors; v += stride) {
            const uint64_t row = v / per_row;
            const uint64_t col = (v - row * per_row) << 3u;
            float y[8];
            const uint64_t combine_offset = row * args.combine_stride + col;
            sum8(static_cast<const uint16_t*>(args.own),
                 reinterpret_cast<const uint16_t* const*>(args.peers), args.peer_count,
                 args.self_rank, combine_offset, y);
            const uint16_t* injection = static_cast<const uint16_t*>(args.injection) +
                                        row * args.injection_stride;
            for (uint32_t h = 0; h < args.hc; ++h) {
                const float gate = bf16_to_f32(injection[h]);
                const uint64_t offset = row * args.raw_stride +
                                        static_cast<uint64_t>(h) * args.hidden + col;
                float out[8];
                load8(static_cast<const uint16_t*>(args.raw) + offset, out);
#pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) out[j] += y[j] * gate;
                store8(static_cast<uint16_t*>(args.out) +
                           row * args.output_stride +
                           static_cast<uint64_t>(h) * args.hidden + col,
                       out);
            }
        }
        return;
    }
    const uint64_t width = static_cast<uint64_t>(args.hc) * args.hidden;
    const uint64_t total = args.rows * width;
    const uint32_t ranks = args.peer_count + 1u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const uint64_t row = i / width;
        const uint64_t rest = i - row * width;
        const uint32_t h = static_cast<uint32_t>(rest / args.hidden);
        const uint64_t col = rest - static_cast<uint64_t>(h) * args.hidden;
        float value = 0.0f;
        uint32_t p = 0u;
        for (uint32_t r = 0u; r < ranks; ++r) {
            const uint16_t* src = (r == args.self_rank)
                ? static_cast<const uint16_t*>(args.own)
                : reinterpret_cast<const uint16_t* const*>(args.peers)[p++];
            value += bf16_to_f32(src[row * args.combine_stride + col]);
        }
        const float gate = bf16_to_f32(
            static_cast<const uint16_t*>(args.injection)[row * args.injection_stride + h]);
        const uint64_t offset = row * args.raw_stride +
                                static_cast<uint64_t>(h) * args.hidden + col;
        const float raw = bf16_to_f32(static_cast<const uint16_t*>(args.raw)[offset]);
        static_cast<uint16_t*>(args.out)[row * args.output_stride +
                                         static_cast<uint64_t>(h) * args.hidden + col] =
            f32_to_bf16(raw + value * gate);
    }
}

__device__ __forceinline__ void apply_chunk4_and_accum(
    const detail::bf16* raw_row, uint64_t h_off, uint32_t col,
    detail::RmsF32x4 yv, float gate, detail::bf16* apply_row,
    uint64_t& packed_out, float& sum0, float& sum1, bool do_accum) {
    const detail::RmsF32x4 r = detail::rms_load_bf16_x4(raw_row + h_off + col);
    detail::RmsF32x4 out_v;
    out_v.x0 = r.x0 + yv.x0 * gate;
    out_v.x1 = r.x1 + yv.x1 * gate;
    out_v.x2 = r.x2 + yv.x2 * gate;
    out_v.x3 = r.x3 + yv.x3 * gate;
    const uint64_t pk = pack4_bf16(out_v);
    *reinterpret_cast<uint64_t*>(apply_row + h_off + col) = pk;
    packed_out = pk;
    if (do_accum) {
        const detail::RmsF32x4 x = unpack4_bf16(pk);
        detail::rms_accumulate_squares(x, sum0, sum1);
    }
}

__device__ __forceinline__ void store_norm_chunk4(
    uint64_t packed_x, const detail::bf16* weight_base, uint64_t h_off,
    uint32_t col, float inv, detail::bf16* norm_row) {
    const detail::RmsF32x4 x = unpack4_bf16(packed_x);
    const detail::RmsF32x4 w = detail::rms_load_bf16_x4(weight_base + h_off + col);
    detail::RmsF32x4 y;
    y.x0 = (x.x0 * inv) * (1.0f + w.x0);
    y.x1 = (x.x1 * inv) * (1.0f + w.x1);
    y.x2 = (x.x2 * inv) * (1.0f + w.x2);
    y.x3 = (x.x3 * inv) * (1.0f + w.x3);
    detail::rms_store_bf16_x4(norm_row + h_off + col, y);
}

__global__ __launch_bounds__(256u) void tp_sum_hyper_apply_rmsnorm_single_kernel(
    TpSumHyperApplyRmsNormArgs args) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t row = blockIdx.x;
    if (row >= args.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t step = blockDim.x << 2u;
    const uint32_t c0 = tid << 2u;
    const uint32_t c1 = c0 + step;
    const uint32_t c2 = c1 + step;
    const uint32_t c3 = c2 + step;
    const bool a0 = c0 < args.hidden;
    const bool a1 = c1 < args.hidden;
    const bool a2 = c2 < args.hidden;
    const bool a3 = c3 < args.hidden;
    const uint16_t* own = static_cast<const uint16_t*>(args.own);
    const uint16_t* const* peers = reinterpret_cast<const uint16_t* const*>(args.peers);
    const uint64_t comb_base = row * args.combine_stride;
    detail::RmsF32x4 y0{};
    detail::RmsF32x4 y1{};
    detail::RmsF32x4 y2{};
    detail::RmsF32x4 y3{};
    if (a0) y0 = sum4_bf16(own, peers, args.peer_count, args.self_rank, comb_base + c0);
    if (a1) y1 = sum4_bf16(own, peers, args.peer_count, args.self_rank, comb_base + c1);
    if (a2) y2 = sum4_bf16(own, peers, args.peer_count, args.self_rank, comb_base + c2);
    if (a3) y3 = sum4_bf16(own, peers, args.peer_count, args.self_rank, comb_base + c3);

    __shared__ float wave_sums[8];
    const detail::bf16* raw_row =
        static_cast<const detail::bf16*>(args.raw) + row * args.raw_stride;
    const uint16_t* inj_row =
        static_cast<const uint16_t*>(args.injection) + row * args.injection_stride;
    detail::bf16* apply_row =
        static_cast<detail::bf16*>(args.out) + row * args.output_stride;
    detail::bf16* norm_row =
        static_cast<detail::bf16*>(args.norm_out) + row * args.norm_output_stride;
    const detail::bf16* weight_base = static_cast<const detail::bf16*>(args.norm_weight);

    for (uint32_t h = 0u; h < args.hc; ++h) {
        const float gate = bf16_to_f32(inj_row[h]);
        const uint64_t h_off = static_cast<uint64_t>(h) * args.hidden;
        uint64_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        if (a0) apply_chunk4_and_accum(raw_row, h_off, c0, y0, gate, apply_row, p0, sum0, sum1, true);
        if (a1) apply_chunk4_and_accum(raw_row, h_off, c1, y1, gate, apply_row, p1, sum0, sum1, true);
        if (a2) apply_chunk4_and_accum(raw_row, h_off, c2, y2, gate, apply_row, p2, sum0, sum1, true);
        if (a3) apply_chunk4_and_accum(raw_row, h_off, c3, y3, gate, apply_row, p3, sum0, sum1, true);
        const float inv = detail::rms_block_inverse_safe(
            sum0 + sum1, wave_sums, args.hidden, args.eps,
            [&](size_t base, uint32_t) -> detail::RmsF32x4 {
                return detail::rms_load_bf16_x4(apply_row + h_off + base);
            });
        if (a0) store_norm_chunk4(p0, weight_base, h_off, c0, inv, norm_row);
        if (a1) store_norm_chunk4(p1, weight_base, h_off, c1, inv, norm_row);
        if (a2) store_norm_chunk4(p2, weight_base, h_off, c2, inv, norm_row);
        if (a3) store_norm_chunk4(p3, weight_base, h_off, c3, inv, norm_row);
    }
}

__global__ __launch_bounds__(kThreads) void tp_split_residual_bf16_kernel(
    TpSplitResidualArgs args) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    if (args.src_is_f32) {
        const bool vectorized =
            ((reinterpret_cast<uintptr_t>(args.src_lo) |
              reinterpret_cast<uintptr_t>(args.src_hi)) & 15u) == 0u &&
            ((reinterpret_cast<uintptr_t>(args.out) |
              reinterpret_cast<uintptr_t>(args.residual)) & 7u) == 0u &&
            (args.features & 3u) == 0u && (args.lo_stride & 3u) == 0u &&
            (args.hi_stride & 3u) == 0u && (args.residual_stride & 3u) == 0u &&
            (args.output_stride & 3u) == 0u;
        if (vectorized) {
            const uint64_t per_row = args.features >> 2u;
            const uint64_t vectors = args.rows * per_row;
            for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 v < vectors; v += stride) {
                const uint64_t row = v / per_row;
                const uint64_t col = (v - row * per_row) << 2u;
                const float* src = row < args.split_row
                    ? static_cast<const float*>(args.src_lo) + row * args.lo_stride + col
                    : static_cast<const float*>(args.src_hi) +
                          (row - args.split_row) * args.hi_stride + col;
                const detail::RmsF32x4 yv = detail::rms_load_f32_x4(src);
                const detail::RmsF32x4 rv = detail::rms_load_bf16_x4(
                    static_cast<const detail::bf16*>(args.residual) +
                    row * args.residual_stride + col);
                detail::RmsF32x4 ov{yv.x0 + rv.x0, yv.x1 + rv.x1, yv.x2 + rv.x2, yv.x3 + rv.x3};
                *reinterpret_cast<uint64_t*>(
                    static_cast<uint16_t*>(args.out) + row * args.output_stride + col) =
                    pack4_bf16(ov);
            }
            return;
        }
        const uint64_t total = args.rows * args.features;
        for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < total; i += stride) {
            const uint64_t row = i / args.features;
            const uint64_t col = i - row * args.features;
            const float* src = row < args.split_row
                ? static_cast<const float*>(args.src_lo) + row * args.lo_stride + col
                : static_cast<const float*>(args.src_hi) +
                      (row - args.split_row) * args.hi_stride + col;
            const float value =
                *src +
                bf16_to_f32(static_cast<const uint16_t*>(args.residual)[row * args.residual_stride + col]);
            static_cast<uint16_t*>(args.out)[row * args.output_stride + col] = f32_to_bf16(value);
        }
        return;
    }
    const bool vectorized = ((
        reinterpret_cast<uintptr_t>(args.src_lo) |
        reinterpret_cast<uintptr_t>(args.src_hi) |
        reinterpret_cast<uintptr_t>(args.out) |
        reinterpret_cast<uintptr_t>(args.residual)) & 15u) == 0u &&
                            (args.features & 7u) == 0u && (args.lo_stride & 7u) == 0u &&
                            (args.hi_stride & 7u) == 0u && (args.residual_stride & 7u) == 0u &&
                            (args.output_stride & 7u) == 0u;
    if (vectorized) {
        const uint64_t per_row = args.features >> 3u;
        const uint64_t vectors = args.rows * per_row;
        for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             v < vectors; v += stride) {
            const uint64_t row = v / per_row;
            const uint64_t col = (v - row * per_row) << 3u;
            const uint16_t* src = row < args.split_row
                ? static_cast<const uint16_t*>(args.src_lo) + row * args.lo_stride + col
                : static_cast<const uint16_t*>(args.src_hi) +
                      (row - args.split_row) * args.hi_stride + col;
            float acc[8];
            load8(src, acc);
            add8(static_cast<const uint16_t*>(args.residual) +
                     row * args.residual_stride + col,
                 acc);
            store8(static_cast<uint16_t*>(args.out) + row * args.output_stride + col, acc);
        }
        return;
    }
    const uint64_t total = args.rows * args.features;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const uint64_t row = i / args.features;
        const uint64_t col = i - row * args.features;
        const uint16_t* src = row < args.split_row
            ? static_cast<const uint16_t*>(args.src_lo) + row * args.lo_stride + col
            : static_cast<const uint16_t*>(args.src_hi) +
                  (row - args.split_row) * args.hi_stride + col;
        const float value =
            bf16_to_f32(*src) +
            bf16_to_f32(static_cast<const uint16_t*>(args.residual)[row * args.residual_stride + col]);
        static_cast<uint16_t*>(args.out)[row * args.output_stride + col] = f32_to_bf16(value);
    }
}

template <bool kWithRmsNorm, bool kSrcF32>
__global__ __launch_bounds__(256u) void tp_split_hyper_apply_single_kernel(
    TpSplitHyperApplyArgs args) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t row = blockIdx.x;
    if (row >= args.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t step = blockDim.x << 2u;
    const uint32_t c0 = tid << 2u;
    const uint32_t c1 = c0 + step;
    const uint32_t c2 = c1 + step;
    const uint32_t c3 = c2 + step;
    const bool a0 = c0 < args.hidden;
    const bool a1 = c1 < args.hidden;
    const bool a2 = c2 < args.hidden;
    const bool a3 = c3 < args.hidden;
    detail::RmsF32x4 y0{};
    detail::RmsF32x4 y1{};
    detail::RmsF32x4 y2{};
    detail::RmsF32x4 y3{};
    if constexpr (kSrcF32) {
        const float* src_row = row < args.split_row
            ? static_cast<const float*>(args.src_lo) + row * args.lo_stride
            : static_cast<const float*>(args.src_hi) + (row - args.split_row) * args.hi_stride;
        if (a0) y0 = detail::rms_load_f32_x4(src_row + c0);
        if (a1) y1 = detail::rms_load_f32_x4(src_row + c1);
        if (a2) y2 = detail::rms_load_f32_x4(src_row + c2);
        if (a3) y3 = detail::rms_load_f32_x4(src_row + c3);
    } else {
        const detail::bf16* src_row = row < args.split_row
            ? static_cast<const detail::bf16*>(args.src_lo) + row * args.lo_stride
            : static_cast<const detail::bf16*>(args.src_hi) + (row - args.split_row) * args.hi_stride;
        if (a0) y0 = detail::rms_load_bf16_x4(src_row + c0);
        if (a1) y1 = detail::rms_load_bf16_x4(src_row + c1);
        if (a2) y2 = detail::rms_load_bf16_x4(src_row + c2);
        if (a3) y3 = detail::rms_load_bf16_x4(src_row + c3);
    }
    __shared__ float wave_sums[8];
    const detail::bf16* raw_row =
        static_cast<const detail::bf16*>(args.raw) + row * args.raw_stride;
    const uint16_t* inj_row =
        static_cast<const uint16_t*>(args.injection) + row * args.injection_stride;
    detail::bf16* apply_row =
        static_cast<detail::bf16*>(args.out) + row * args.output_stride;
    detail::bf16* norm_row =
        kWithRmsNorm ? (static_cast<detail::bf16*>(args.norm_out) + row * args.norm_output_stride)
                     : nullptr;
    const detail::bf16* weight_base =
        kWithRmsNorm ? static_cast<const detail::bf16*>(args.norm_weight) : nullptr;
    for (uint32_t h = 0u; h < args.hc; ++h) {
        const float gate = bf16_to_f32(inj_row[h]);
        const uint64_t h_off = static_cast<uint64_t>(h) * args.hidden;
        uint64_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        if (a0) apply_chunk4_and_accum(raw_row, h_off, c0, y0, gate, apply_row, p0, sum0, sum1, kWithRmsNorm);
        if (a1) apply_chunk4_and_accum(raw_row, h_off, c1, y1, gate, apply_row, p1, sum0, sum1, kWithRmsNorm);
        if (a2) apply_chunk4_and_accum(raw_row, h_off, c2, y2, gate, apply_row, p2, sum0, sum1, kWithRmsNorm);
        if (a3) apply_chunk4_and_accum(raw_row, h_off, c3, y3, gate, apply_row, p3, sum0, sum1, kWithRmsNorm);
        if constexpr (kWithRmsNorm) {
            const float inv = detail::rms_block_inverse_safe(
                sum0 + sum1, wave_sums, args.hidden, args.eps,
                [&](size_t base, uint32_t) -> detail::RmsF32x4 {
                    return detail::rms_load_bf16_x4(apply_row + h_off + base);
                });
            if (a0) store_norm_chunk4(p0, weight_base, h_off, c0, inv, norm_row);
            if (a1) store_norm_chunk4(p1, weight_base, h_off, c1, inv, norm_row);
            if (a2) store_norm_chunk4(p2, weight_base, h_off, c2, inv, norm_row);
            if (a3) store_norm_chunk4(p3, weight_base, h_off, c3, inv, norm_row);
        }
    }
}

__device__ float tp_apply_sum(const TpSumHyperApplyRmsNormArgs& args, uint64_t row, uint32_t col) {
    float sum = 0.0f;
    uint32_t p = 0u;
    for (uint32_t r = 0; r <= args.peer_count; ++r) {
        const void* src = r == args.self_rank ? args.own : args.peers[p++];
        sum += bf16_to_f32(static_cast<const uint16_t*>(src)[row * args.combine_stride + col]);
    }
    return sum;
}

__device__ float tp_apply_sum(const TpSplitHyperApplyArgs& args, uint64_t row, uint32_t col) {
    const bool lo = row < args.split_row;
    const void* src = lo ? args.src_lo : args.src_hi;
    const uint64_t idx = (lo ? row * args.lo_stride : (row - args.split_row) * args.hi_stride) + col;
    return args.src_is_f32 ? static_cast<const float*>(src)[idx]
                           : bf16_to_f32(static_cast<const uint16_t*>(src)[idx]);
}

template <bool WithNorm, typename Args>
__global__ __launch_bounds__(kThreads) void tp_hyper_apply_general_kernel(Args args) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t row = blockIdx.x;
    const auto* raw = static_cast<const uint16_t*>(args.raw) + row * args.raw_stride;
    const auto* injection = static_cast<const uint16_t*>(args.injection) + row * args.injection_stride;
    auto* out = static_cast<uint16_t*>(args.out) + row * args.output_stride;
    for (uint32_t h = 0; h < args.hc; ++h) {
        const float gate = bf16_to_f32(injection[h]);
        const uint64_t offset = static_cast<uint64_t>(h) * args.hidden;
        for (uint64_t col = threadIdx.x; col < args.hidden; col += blockDim.x) {
            const float y = tp_apply_sum(args, row, static_cast<uint32_t>(col));
            out[offset + col] = f32_to_bf16(bf16_to_f32(raw[offset + col]) + y * gate);
        }
        if constexpr (WithNorm) {
            __syncthreads();
            detail::rmsnorm_row_body<RmsNormDataType::BF16, RmsNormDataType::BF16,
                                     RmsNormDataType::BF16, RmsNormWeightLayout::PER_FEATURE,
                                     RmsNormWeightMode::ONE_PLUS>(
                args.out, args.norm_weight, args.norm_out, blockIdx.x, h, args.hidden,
                args.output_stride, args.norm_output_stride, args.eps);
        }
    }
}

uint32_t grid_for(uint64_t work) {
    const uint64_t blocks = (work + kThreads - 1u) / kThreads;
    if (blocks == 0u) return 1u;
    return static_cast<uint32_t>(blocks > kMaxBlocks ? kMaxBlocks : blocks);
}



}  // namespace

hipError_t launch_tp_sum_residual_bf16(const TpSumResidualArgs& args, hipStream_t stream) {
    if (args.out == nullptr || args.own == nullptr || args.residual == nullptr ||
        args.peers == nullptr || args.peer_count == 0u || args.self_rank > args.peer_count) {
        return hipErrorInvalidValue;
    }
    if (args.rows == 0u || args.features == 0u) return hipErrorInvalidValue;
    tp_sum_residual_bf16_kernel<<<grid_for(args.rows * args.features), kThreads, 0, stream>>>(
        args);
    return hipGetLastError();
}

hipError_t launch_tp_sum_hyper_apply_bf16(const TpSumHyperApplyArgs& args,
                                          hipStream_t stream) {
    if (args.out == nullptr || args.own == nullptr || args.raw == nullptr ||
        args.injection == nullptr || args.peers == nullptr || args.peer_count == 0u ||
        args.self_rank > args.peer_count) {
        return hipErrorInvalidValue;
    }
    if (args.rows == 0u || args.hidden == 0u || args.hc == 0u) return hipErrorInvalidValue;
    tp_sum_hyper_apply_bf16_kernel<<<grid_for(args.rows * args.hidden), kThreads, 0,
                                     stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_tp_sum_hyper_apply_rmsnorm_bf16(const TpSumHyperApplyRmsNormArgs& args,
                                                  hipStream_t stream) {
    if (args.out == nullptr || args.norm_out == nullptr || args.own == nullptr ||
        args.raw == nullptr || args.injection == nullptr || args.norm_weight == nullptr ||
        args.peers == nullptr || args.peer_count == 0u || args.self_rank > args.peer_count) {
        return hipErrorInvalidValue;
    }
    if (args.rows == 0u || args.hidden == 0u || args.hc == 0u) return hipErrorInvalidValue;
    const uint64_t width = static_cast<uint64_t>(args.hidden) * args.hc;
    if (args.rows > UINT32_MAX || args.combine_stride < args.hidden ||
        args.raw_stride < width || args.output_stride < width ||
        args.injection_stride < args.hc || args.norm_output_stride < width) {
        return hipErrorInvalidValue;
    }
    const bool single_ok =
        args.hidden <= 4096u && (args.hidden & 3u) == 0u &&
        (args.combine_stride & 3u) == 0u && (args.raw_stride & 3u) == 0u &&
        (args.output_stride & 3u) == 0u && (args.norm_output_stride & 3u) == 0u &&
        ((reinterpret_cast<uintptr_t>(args.own) |
          reinterpret_cast<uintptr_t>(args.out) |
          reinterpret_cast<uintptr_t>(args.norm_out) |
          reinterpret_cast<uintptr_t>(args.raw) |
          reinterpret_cast<uintptr_t>(args.norm_weight)) & 7u) == 0u;
    const uint32_t threads = detail::rmsnorm_block_size(args.hidden);
    if (single_ok) {
        tp_sum_hyper_apply_rmsnorm_single_kernel<<<static_cast<uint32_t>(args.rows), threads, 0,
                                                   stream>>>(args);
        return hipGetLastError();
    }
    tp_hyper_apply_general_kernel<true>
        <<<static_cast<uint32_t>(args.rows), threads, 0, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_tp_split_residual_bf16(const TpSplitResidualArgs& args,
                                         hipStream_t stream) {
    if (args.out == nullptr || args.src_lo == nullptr || args.src_hi == nullptr ||
        args.residual == nullptr || args.rows == 0u || args.features == 0u) {
        return hipErrorInvalidValue;
    }
    tp_split_residual_bf16_kernel<<<grid_for(args.rows * args.features), kThreads, 0, stream>>>(
        args);
    return hipGetLastError();
}

hipError_t launch_tp_split_hyper_apply_bf16(const TpSplitHyperApplyArgs& args,
                                            hipStream_t stream) {
    if (args.out == nullptr || args.src_lo == nullptr || args.src_hi == nullptr ||
        args.raw == nullptr || args.injection == nullptr ||
        args.rows == 0u || args.hidden == 0u || args.hc == 0u) {
        return hipErrorInvalidValue;
    }
    if (args.with_rmsnorm && (args.norm_out == nullptr || args.norm_weight == nullptr)) {
        return hipErrorInvalidValue;
    }
    const uintptr_t src_align_mask = args.src_is_f32 ? 15u : 7u;
    const uint64_t width = static_cast<uint64_t>(args.hidden) * args.hc;
    if (args.rows > UINT32_MAX || args.split_row > args.rows ||
        args.lo_stride < args.hidden || args.hi_stride < args.hidden ||
        args.raw_stride < width || args.output_stride < width ||
        args.injection_stride < args.hc || (args.with_rmsnorm && args.norm_output_stride < width)) {
        return hipErrorInvalidValue;
    }
    const bool single_ok =
        args.hidden <= 4096u && (args.hidden & 3u) == 0u &&
        (args.lo_stride & 3u) == 0u && (args.hi_stride & 3u) == 0u &&
        (args.raw_stride & 3u) == 0u && (args.output_stride & 3u) == 0u &&
        (!args.with_rmsnorm || (args.norm_output_stride & 3u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(args.src_lo) |
           reinterpret_cast<uintptr_t>(args.src_hi)) & src_align_mask) == 0u) &&
        ((reinterpret_cast<uintptr_t>(args.out) |
          reinterpret_cast<uintptr_t>(args.raw) |
          (args.with_rmsnorm ? (reinterpret_cast<uintptr_t>(args.norm_out) |
                                reinterpret_cast<uintptr_t>(args.norm_weight))
                             : 0u)) & 7u) == 0u;
    const uint32_t threads = detail::rmsnorm_block_size(args.hidden);
    if (single_ok) {
        if (args.with_rmsnorm) {
            if (args.src_is_f32) {
                tp_split_hyper_apply_single_kernel<true, true>
                    <<<static_cast<uint32_t>(args.rows), threads, 0, stream>>>(args);
            } else {
                tp_split_hyper_apply_single_kernel<true, false>
                    <<<static_cast<uint32_t>(args.rows), threads, 0, stream>>>(args);
            }
        } else {
            if (args.src_is_f32) {
                tp_split_hyper_apply_single_kernel<false, true>
                    <<<static_cast<uint32_t>(args.rows), threads, 0, stream>>>(args);
            } else {
                tp_split_hyper_apply_single_kernel<false, false>
                    <<<static_cast<uint32_t>(args.rows), threads, 0, stream>>>(args);
            }
        }
        return hipGetLastError();
    }
    if (args.with_rmsnorm) {
        tp_hyper_apply_general_kernel<true>
            <<<static_cast<uint32_t>(args.rows), threads, 0, stream>>>(args);
    } else {
        tp_hyper_apply_general_kernel<false>
            <<<static_cast<uint32_t>(args.rows), threads, 0, stream>>>(args);
    }
    return hipGetLastError();
}

}  // namespace shelf::kernel
