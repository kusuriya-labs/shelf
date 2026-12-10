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

__device__ __forceinline__ uint32_t tp_quad_index(uint64_t row, const uint64_t (&q_bounds)[4]) {
    if (row >= q_bounds[2]) {
        return row >= q_bounds[3] ? 3u : 2u;
    }
    return row >= q_bounds[1] ? 1u : 0u;
}

__global__ __launch_bounds__(kThreads) void tp_quad_residual_bf16_kernel(
    TpQuadResidualArgs args) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uintptr_t src_bits = reinterpret_cast<uintptr_t>(args.src_q[0]) |
                               reinterpret_cast<uintptr_t>(args.src_q[1]) |
                               reinterpret_cast<uintptr_t>(args.src_q[2]) |
                               reinterpret_cast<uintptr_t>(args.src_q[3]);
    if (args.src_is_f32) {
        const bool vectorized =
            (src_bits & 15u) == 0u &&
            ((reinterpret_cast<uintptr_t>(args.out) |
              reinterpret_cast<uintptr_t>(args.residual)) & 7u) == 0u &&
            (args.features & 3u) == 0u && (args.src_stride & 3u) == 0u &&
            (args.residual_stride & 3u) == 0u && (args.output_stride & 3u) == 0u;
        if (vectorized) {
            const uint64_t per_row = args.features >> 2u;
            const uint64_t vectors = args.rows * per_row;
            for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 v < vectors; v += stride) {
                const uint64_t row = v / per_row;
                const uint64_t col = (v - row * per_row) << 2u;
                const uint32_t q = tp_quad_index(row, args.q_bounds);
                const float* src = static_cast<const float*>(args.src_q[q]) +
                                   (row - args.q_bounds[q]) * args.src_stride + col;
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
            const uint32_t q = tp_quad_index(row, args.q_bounds);
            const float* src = static_cast<const float*>(args.src_q[q]) +
                               (row - args.q_bounds[q]) * args.src_stride + col;
            const float value =
                *src +
                bf16_to_f32(static_cast<const uint16_t*>(args.residual)[row * args.residual_stride + col]);
            static_cast<uint16_t*>(args.out)[row * args.output_stride + col] = f32_to_bf16(value);
        }
        return;
    }
    const bool vectorized =
        ((src_bits | reinterpret_cast<uintptr_t>(args.out) |
          reinterpret_cast<uintptr_t>(args.residual)) & 15u) == 0u &&
        (args.features & 7u) == 0u && (args.src_stride & 7u) == 0u &&
        (args.residual_stride & 7u) == 0u && (args.output_stride & 7u) == 0u;
    if (vectorized) {
        const uint64_t per_row = args.features >> 3u;
        const uint64_t vectors = args.rows * per_row;
        for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             v < vectors; v += stride) {
            const uint64_t row = v / per_row;
            const uint64_t col = (v - row * per_row) << 3u;
            const uint32_t q = tp_quad_index(row, args.q_bounds);
            const uint16_t* src = static_cast<const uint16_t*>(args.src_q[q]) +
                                  (row - args.q_bounds[q]) * args.src_stride + col;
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
        const uint32_t q = tp_quad_index(row, args.q_bounds);
        const uint16_t* src = static_cast<const uint16_t*>(args.src_q[q]) +
                              (row - args.q_bounds[q]) * args.src_stride + col;
        const float value =
            bf16_to_f32(*src) +
            bf16_to_f32(static_cast<const uint16_t*>(args.residual)[row * args.residual_stride + col]);
        static_cast<uint16_t*>(args.out)[row * args.output_stride + col] = f32_to_bf16(value);
    }
}

template <bool kWithRmsNorm, bool kSrcF32>
__global__ __launch_bounds__(256u) void tp_quad_hyper_apply_single_kernel(
    TpQuadHyperApplyArgs args) {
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
    const uint32_t q = tp_quad_index(row, args.q_bounds);
    const uint64_t local_row = row - args.q_bounds[q];
    detail::RmsF32x4 y0{};
    detail::RmsF32x4 y1{};
    detail::RmsF32x4 y2{};
    detail::RmsF32x4 y3{};
    if constexpr (kSrcF32) {
        const float* src_row = static_cast<const float*>(args.src_q[q]) + local_row * args.src_stride;
        if (a0) y0 = detail::rms_load_f32_x4(src_row + c0);
        if (a1) y1 = detail::rms_load_f32_x4(src_row + c1);
        if (a2) y2 = detail::rms_load_f32_x4(src_row + c2);
        if (a3) y3 = detail::rms_load_f32_x4(src_row + c3);
    } else {
        const detail::bf16* src_row =
            static_cast<const detail::bf16*>(args.src_q[q]) + local_row * args.src_stride;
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

__device__ float tp_apply_sum(const TpQuadHyperApplyArgs& args, uint64_t row, uint32_t col) {
    const uint32_t q = tp_quad_index(row, args.q_bounds);
    const void* src = args.src_q[q];
    const uint64_t idx = (row - args.q_bounds[q]) * args.src_stride + col;
    return args.src_is_f32 ? static_cast<const float*>(src)[idx]
                           : bf16_to_f32(static_cast<const uint16_t*>(src)[idx]);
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

struct TpQuadView {
    const void* ptr;
    uint64_t rows;
    uint64_t stride_bytes;

    bool valid(uint32_t alignment) const {
        const auto address = reinterpret_cast<uintptr_t>(ptr);
        return ptr && (address % alignment) == 0u && stride_bytes != 0u &&
               rows <= (UINTPTR_MAX - address) / stride_bytes;
    }

    bool overlaps(const TpQuadView& other) const {
        if (!rows || !other.rows) return false;
        const auto a = reinterpret_cast<uintptr_t>(ptr);
        const auto b = reinterpret_cast<uintptr_t>(other.ptr);
        return a <= b ? rows > (b - a) / stride_bytes : other.rows > (a - b) / other.stride_bytes;
    }
};

template <typename Args>
static bool tp_quad_sources_valid(const Args& args, TpQuadView out, TpQuadView norm) {
    const uint32_t size = args.src_is_f32 ? sizeof(float) : sizeof(uint16_t);
    for (uint32_t q = 0u; q < 4u; ++q) {
        uint64_t end = q == 3u ? args.rows : args.q_bounds[q + 1u];
        TpQuadView src{args.src_q[q], end - args.q_bounds[q], uint64_t{size} * args.src_stride};
        if (!src.valid(size) || src.overlaps(out) || src.overlaps(norm)) return false;
    }
    return true;
}

hipError_t launch_tp_quad_residual_bf16(const TpQuadResidualArgs& args,
                                        hipStream_t stream) {
    if (args.out == nullptr || args.residual == nullptr ||
        args.src_q[0] == nullptr || args.src_q[1] == nullptr ||
        args.src_q[2] == nullptr || args.src_q[3] == nullptr ||
        args.rows == 0u || args.features == 0u) {
        return hipErrorInvalidValue;
    }
    if (args.src_stride < args.features || args.residual_stride < args.features ||
        args.output_stride < args.features ||
        args.rows > SIZE_MAX / (args.src_is_f32 ? sizeof(float) : sizeof(uint16_t)) / args.src_stride ||
        args.rows > SIZE_MAX / sizeof(uint16_t) / args.residual_stride ||
        args.rows > SIZE_MAX / sizeof(uint16_t) / args.output_stride ||
        args.q_bounds[0] != 0u || args.q_bounds[0] > args.q_bounds[1] ||
        args.q_bounds[1] > args.q_bounds[2] || args.q_bounds[2] > args.q_bounds[3] ||
        args.q_bounds[3] > args.rows) {
        return hipErrorInvalidValue;
    }
    const TpQuadView out{args.out, args.rows, 2ull * args.output_stride};
    const TpQuadView residual{args.residual, args.rows, 2ull * args.residual_stride};
    if (!out.valid(2u) || !residual.valid(2u) ||
        (out.overlaps(residual) && (out.ptr != residual.ptr || out.stride_bytes != residual.stride_bytes)) ||
        !tp_quad_sources_valid(args, out, {})) return hipErrorInvalidValue;
    tp_quad_residual_bf16_kernel<<<grid_for(args.rows * args.features), kThreads, 0, stream>>>(
        args);
    return hipGetLastError();
}

hipError_t launch_tp_quad_hyper_apply_bf16(const TpQuadHyperApplyArgs& args,
                                           hipStream_t stream) {
    if (args.out == nullptr || args.raw == nullptr || args.injection == nullptr ||
        args.src_q[0] == nullptr || args.src_q[1] == nullptr ||
        args.src_q[2] == nullptr || args.src_q[3] == nullptr ||
        args.rows == 0u || args.hidden == 0u || args.hc == 0u) {
        return hipErrorInvalidValue;
    }
    if (args.with_rmsnorm && (args.norm_out == nullptr || args.norm_weight == nullptr)) {
        return hipErrorInvalidValue;
    }
    const uintptr_t src_align_mask = args.src_is_f32 ? 15u : 7u;
    const uint64_t width = static_cast<uint64_t>(args.hidden) * args.hc;
    if (args.rows > UINT32_MAX || args.q_bounds[0] != 0u ||
        args.q_bounds[0] > args.q_bounds[1] || args.q_bounds[1] > args.q_bounds[2] ||
        args.q_bounds[2] > args.q_bounds[3] || args.q_bounds[3] > args.rows ||
        args.src_stride < args.hidden || args.raw_stride < width ||
        args.output_stride < width || args.injection_stride < args.hc ||
        (args.with_rmsnorm && args.norm_output_stride < width)) {
        return hipErrorInvalidValue;
    }
    const TpQuadView out{args.out, args.rows, 2ull * args.output_stride};
    const TpQuadView raw{args.raw, args.rows, 2ull * args.raw_stride};
    const TpQuadView injection{args.injection, args.rows, 2ull * args.injection_stride};
    const TpQuadView norm{args.norm_out, args.with_rmsnorm ? args.rows : 0u, 2ull * args.norm_output_stride};
    const TpQuadView weight{args.norm_weight, args.hc, 2ull * args.hidden};
    if (!out.valid(2u) || !raw.valid(2u) || !injection.valid(2u) || out.overlaps(injection) ||
        (out.overlaps(raw) && (out.ptr != raw.ptr || out.stride_bytes != raw.stride_bytes)) ||
        (args.with_rmsnorm && (!norm.valid(2u) || !weight.valid(2u) || norm.overlaps(out) ||
                              norm.overlaps(raw) || norm.overlaps(injection) ||
                              norm.overlaps(weight) || out.overlaps(weight))) ||
        !tp_quad_sources_valid(args, out, norm)) return hipErrorInvalidValue;
    const uintptr_t src_bits = reinterpret_cast<uintptr_t>(args.src_q[0]) |
                               reinterpret_cast<uintptr_t>(args.src_q[1]) |
                               reinterpret_cast<uintptr_t>(args.src_q[2]) |
                               reinterpret_cast<uintptr_t>(args.src_q[3]);
    const bool single_ok =
        args.hidden <= 4096u && (args.hidden & 3u) == 0u &&
        (args.src_stride & 3u) == 0u && (args.raw_stride & 3u) == 0u &&
        (args.output_stride & 3u) == 0u &&
        (!args.with_rmsnorm || (args.norm_output_stride & 3u) == 0u) &&
        ((src_bits & src_align_mask) == 0u) &&
        ((reinterpret_cast<uintptr_t>(args.out) |
          reinterpret_cast<uintptr_t>(args.raw) |
          (args.with_rmsnorm ? (reinterpret_cast<uintptr_t>(args.norm_out) |
                                reinterpret_cast<uintptr_t>(args.norm_weight))
                             : 0u)) & 7u) == 0u;
    const uint32_t threads = detail::rmsnorm_block_size(args.hidden);
    if (single_ok) {
        if (args.with_rmsnorm) {
            if (args.src_is_f32) {
                tp_quad_hyper_apply_single_kernel<true, true>
                    <<<static_cast<uint32_t>(args.rows), threads, 0, stream>>>(args);
            } else {
                tp_quad_hyper_apply_single_kernel<true, false>
                    <<<static_cast<uint32_t>(args.rows), threads, 0, stream>>>(args);
            }
        } else {
            if (args.src_is_f32) {
                tp_quad_hyper_apply_single_kernel<false, true>
                    <<<static_cast<uint32_t>(args.rows), threads, 0, stream>>>(args);
            } else {
                tp_quad_hyper_apply_single_kernel<false, false>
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

namespace {

__device__ __forceinline__ void add_u4_bf16x8(uint4 packed, float (&acc)[8]) {
    const uint32_t w[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        acc[2u * p + 0u] += bf16_to_f32(static_cast<uint16_t>(w[p] & 0xFFFFu));
        acc[2u * p + 1u] += bf16_to_f32(static_cast<uint16_t>(w[p] >> 16u));
    }
}

__device__ __forceinline__ void fma_u4_bf16x8(uint4 packed, float scale, float (&acc)[8]) {
    const uint32_t w[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        acc[2u * p + 0u] = __fmaf_rn(scale, bf16_to_f32(static_cast<uint16_t>(w[p] & 0xFFFFu)), acc[2u * p + 0u]);
        acc[2u * p + 1u] = __fmaf_rn(scale, bf16_to_f32(static_cast<uint16_t>(w[p] >> 16u)), acc[2u * p + 1u]);
    }
}

__device__ __forceinline__ uint4 pack_u4_bf16x8(const float (&v)[8]) {
    uint32_t w[4];
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        w[p] = static_cast<uint32_t>(f32_to_bf16(v[2u * p + 0u])) |
               (static_cast<uint32_t>(f32_to_bf16(v[2u * p + 1u])) << 16u);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ uint4 apply_u4_bf16x8(uint4 rv, const float (&yv)[8], float inj) {
    const uint32_t rw[4] = {rv.x, rv.y, rv.z, rv.w};
    uint32_t ow[4];
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const float a0 = bf16_to_f32(static_cast<uint16_t>(rw[p] & 0xFFFFu));
        const float a1 = bf16_to_f32(static_cast<uint16_t>(rw[p] >> 16u));
        ow[p] = static_cast<uint32_t>(f32_to_bf16(__fmaf_rn(inj, yv[2u * p + 0u], a0))) |
                (static_cast<uint32_t>(f32_to_bf16(__fmaf_rn(inj, yv[2u * p + 1u], a1))) << 16u);
    }
    return make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

__device__ __forceinline__ void accum_sq_u4_bf16x8(uint4 av, float& sum0, float& sum1) {
    const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const float v0 = bf16_to_f32(static_cast<uint16_t>(aw[p] & 0xFFFFu));
        const float v1 = bf16_to_f32(static_cast<uint16_t>(aw[p] >> 16u));
        sum0 = __fmaf_rn(v0, v0, sum0);
        sum1 = __fmaf_rn(v1, v1, sum1);
    }
}

__device__ __forceinline__ float max_abs_u4_bf16x8(uint4 av) {
    const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
    float m = 0.0f;
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        m = fmaxf(m, fabsf(bf16_to_f32(static_cast<uint16_t>(aw[p] & 0xFFFFu))));
        m = fmaxf(m, fabsf(bf16_to_f32(static_cast<uint16_t>(aw[p] >> 16u))));
    }
    return m;
}

__device__ __forceinline__ void accum_scaled_sq_u4_bf16x8(
    uint4 av, float max_abs, float& sum0, float& sum1) {
    const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const float v0 = bf16_to_f32(static_cast<uint16_t>(aw[p] & 0xFFFFu)) / max_abs;
        const float v1 = bf16_to_f32(static_cast<uint16_t>(aw[p] >> 16u)) / max_abs;
        sum0 = __fmaf_rn(v0, v0, sum0);
        sum1 = __fmaf_rn(v1, v1, sum1);
    }
}

__device__ __forceinline__ uint4 norm_u4_bf16x8(uint4 av, uint4 wv, float inv) {
    const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
    uint32_t ow[4];
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const float x0 = bf16_to_f32(static_cast<uint16_t>(aw[p] & 0xFFFFu));
        const float x1 = bf16_to_f32(static_cast<uint16_t>(aw[p] >> 16u));
        const float w0 = bf16_to_f32(static_cast<uint16_t>(ww[p] & 0xFFFFu));
        const float w1 = bf16_to_f32(static_cast<uint16_t>(ww[p] >> 16u));
        ow[p] = static_cast<uint32_t>(f32_to_bf16((x0 * inv) * (1.0f + w0))) |
                (static_cast<uint32_t>(f32_to_bf16((x1 * inv) * (1.0f + w1))) << 16u);
    }
    return make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

template <Tp4OneShotMode kMode, bool kHasMoe, uint32_t kRanks>
__global__ __launch_bounds__(512u) void tp4_oneshot_ar_bf16_kernel(Tp4OneShotArgs args) {
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kPeers = kRanks - 1u;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t num_waves = blockDim.x >> 5u;
    const uint32_t col = tid << 3u;
    const bool active = col < args.hidden;

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_aborted;
    __shared__ int32_t s_row[16];
    __shared__ float s_weight[16];
    __shared__ float wave_sums[kHc][16];
    __shared__ float s_inv[kHc];
    __shared__ uint32_t s_rescale[kHc];
    __shared__ float s_scale;

    for (uint32_t row = blockIdx.x; row < args.rows; row += gridDim.x) {
        if (row != blockIdx.x) __syncthreads();
        if (tid == 0u) {
            s_seq = args.my_seq[row] + 1u;
            s_aborted = 0u;
        }
        if constexpr (kHasMoe) {
            if (tid < args.moe_top_k) {
                const size_t at = static_cast<size_t>(row) * args.moe_top_k + tid;
                s_row[tid] = args.moe_slot_row_of[at];
                s_weight[tid] = args.moe_sel_weight[at];
            }
            __syncthreads();
            if (tid == 0u) {
                for (uint32_t i = 1u; i < args.moe_top_k; ++i) {
                    const int32_t key_row = s_row[i];
                    const float key_weight = s_weight[i];
                    int32_t j = static_cast<int32_t>(i) - 1;
                    while (j >= 0 && s_row[j] > key_row) {
                        s_row[j + 1] = s_row[j];
                        s_weight[j + 1] = s_weight[j];
                        --j;
                    }
                    s_row[j + 1] = key_row;
                    s_weight[j + 1] = key_weight;
                }
            }
        }
        __syncthreads();

        const uint32_t seq = s_seq;
        const uint32_t slot = seq & 3u;

        uint4 local_u4 = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            if constexpr (kHasMoe) {
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (args.moe_include_experts) {
                    const uint16_t* expert_out = static_cast<const uint16_t*>(args.moe_expert_output);
                    uint32_t j = 0u;
                    for (; j + 4u <= args.moe_top_k; j += 4u) {
                        const int32_t r0 = s_row[j + 0u];
                        const int32_t r1 = s_row[j + 1u];
                        const int32_t r2 = s_row[j + 2u];
                        const int32_t r3 = s_row[j + 3u];
                        const uint4 v0 = r0 >= 0 ? *reinterpret_cast<const uint4*>(
                            expert_out + static_cast<size_t>(r0) * args.moe_expert_row_stride + col)
                            : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 v1 = r1 >= 0 ? *reinterpret_cast<const uint4*>(
                            expert_out + static_cast<size_t>(r1) * args.moe_expert_row_stride + col)
                            : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 v2 = r2 >= 0 ? *reinterpret_cast<const uint4*>(
                            expert_out + static_cast<size_t>(r2) * args.moe_expert_row_stride + col)
                            : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 v3 = r3 >= 0 ? *reinterpret_cast<const uint4*>(
                            expert_out + static_cast<size_t>(r3) * args.moe_expert_row_stride + col)
                            : make_uint4(0u, 0u, 0u, 0u);
                        if (r0 >= 0) fma_u4_bf16x8(v0, s_weight[j + 0u], acc);
                        if (r1 >= 0) fma_u4_bf16x8(v1, s_weight[j + 1u], acc);
                        if (r2 >= 0) fma_u4_bf16x8(v2, s_weight[j + 2u], acc);
                        if (r3 >= 0) fma_u4_bf16x8(v3, s_weight[j + 3u], acc);
                    }
                    for (; j < args.moe_top_k; ++j) {
                        const int32_t r = s_row[j];
                        if (r < 0) continue;
                        const uint4 v = *reinterpret_cast<const uint4*>(
                            expert_out + static_cast<size_t>(r) * args.moe_expert_row_stride + col);
                        fma_u4_bf16x8(v, s_weight[j], acc);
                    }
                }
                if (args.moe_shared_output != nullptr) {
                    float gate = 0.0f;
                    if (args.moe_gate_bf16) {
                        const uint16_t* gp = static_cast<const uint16_t*>(args.moe_shared_gate_weight);
                        gate = bf16_to_f32(gp[static_cast<size_t>(row) * args.moe_shared_gate_row_stride]);
                    } else {
                        const float* gp = static_cast<const float*>(args.moe_shared_gate_weight);
                        gate = gp[static_cast<size_t>(row) * args.moe_shared_gate_row_stride];
                    }
                    if (args.moe_gate_sigmoid) gate = 1.0f / (1.0f + __expf(-gate));
                    const uint16_t* shared_out = static_cast<const uint16_t*>(args.moe_shared_output);
                    const uint4 sv = *reinterpret_cast<const uint4*>(
                        shared_out + static_cast<size_t>(row) * args.moe_shared_row_stride + col);
                    fma_u4_bf16x8(sv, gate, acc);
                }
                local_u4 = pack_u4_bf16x8(acc);
            } else {
                const uint16_t* own_row =
                    static_cast<const uint16_t*>(args.own) + static_cast<size_t>(row) * args.own_stride;
                local_u4 = *reinterpret_cast<const uint4*>(own_row + col);
            }
            const uint64_t send_u4_off =
                static_cast<uint64_t>(slot) * args.inbox_slot_stride_u4 +
                static_cast<uint64_t>(args.self_rank) * args.inbox_rank_stride_u4 +
                static_cast<uint64_t>(row) * args.inbox_row_stride_u4 + tid;
#pragma unroll
            for (uint32_t p = 0u; p < kPeers; ++p) {
                reinterpret_cast<uint4*>(args.peer_inbox[p])[send_u4_off] = local_u4;
            }
        }

        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        if (tid == 0u) {
            const uint64_t flag_idx =
                ((static_cast<uint64_t>(row) * 4u + slot) * kRanks + args.self_rank) * 16u;
#pragma unroll
            for (uint32_t p = 0u; p < kPeers; ++p) {
                __hip_atomic_store(args.peer_flags[p] + flag_idx, seq,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }

        uint4 rv[kHc];
        float inj[kHc] = {0.f, 0.f, 0.f, 0.f};
        if constexpr (kMode == Tp4OneShotMode::ResidualAdd) {
            if (active) {
                const uint16_t* raw_row =
                    static_cast<const uint16_t*>(args.raw) + static_cast<size_t>(row) * args.raw_stride;
                rv[0] = *reinterpret_cast<const uint4*>(raw_row + col);
            }
        } else if constexpr (kMode == Tp4OneShotMode::HyperApply ||
                             kMode == Tp4OneShotMode::HyperApplyRmsNorm) {
            const uint16_t* inj_row =
                static_cast<const uint16_t*>(args.injection) +
                static_cast<size_t>(row) * args.injection_stride;
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                inj[h] = bf16_to_f32(inj_row[h]);
            }
            if (active) {
                const uint16_t* raw_row =
                    static_cast<const uint16_t*>(args.raw) + static_cast<size_t>(row) * args.raw_stride;
#pragma unroll
                for (uint32_t h = 0u; h < kHc; ++h) {
                    rv[h] = *reinterpret_cast<const uint4*>(
                        raw_row + static_cast<size_t>(h) * args.hidden + col);
                }
            }
        }

        if (tid == 0u) {
            const uint64_t row_slot_base = (static_cast<uint64_t>(row) * 4u + slot) * kRanks;
            uint32_t spin = 0u;
#pragma unroll
            for (uint32_t rk = 0u; rk < kRanks; ++rk) {
                if (rk == args.self_rank) continue;
                uint32_t* fptr = args.my_flags + (row_slot_base + rk) * 16u;
                while (__hip_atomic_load(fptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != seq) {
                    if ((++spin & 63u) == 0u && args.aborted != nullptr &&
                        __hip_atomic_load(args.aborted, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                        s_aborted = 1u;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                }
                if (s_aborted != 0u) break;
            }
            if (s_aborted == 0u) {
                args.my_seq[row] = seq;
            }
        }
        __syncthreads();
        if (s_aborted != 0u) return;
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

        float yv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (active) {
            const volatile uint32_t* my_inbox32 =
                reinterpret_cast<const volatile uint32_t*>(args.my_inbox);
            const uint64_t base_slot_u4 =
                static_cast<uint64_t>(slot) * args.inbox_slot_stride_u4 +
                static_cast<uint64_t>(row) * args.inbox_row_stride_u4 + tid;
#pragma unroll
            for (uint32_t rk = 0u; rk < kRanks; ++rk) {
                uint4 pv;
                if (rk == args.self_rank) {
                    pv = local_u4;
                } else {
                    const uint64_t off32 =
                        (base_slot_u4 + static_cast<uint64_t>(rk) * args.inbox_rank_stride_u4) * 4u;
                    pv.x = my_inbox32[off32 + 0u];
                    pv.y = my_inbox32[off32 + 1u];
                    pv.z = my_inbox32[off32 + 2u];
                    pv.w = my_inbox32[off32 + 3u];
                }
                add_u4_bf16x8(pv, yv);
            }
        }

        if constexpr (kMode == Tp4OneShotMode::Plain) {
            if (active) {
                uint16_t* dst_row =
                    static_cast<uint16_t*>(args.plain_out) + static_cast<size_t>(row) * args.own_stride;
                *reinterpret_cast<uint4*>(dst_row + col) = pack_u4_bf16x8(yv);
            }
        } else if constexpr (kMode == Tp4OneShotMode::ResidualAdd) {
            if (active) {
                add_u4_bf16x8(rv[0], yv);
                uint16_t* dst_row =
                    static_cast<uint16_t*>(args.out) + static_cast<size_t>(row) * args.output_stride;
                *reinterpret_cast<uint4*>(dst_row + col) = pack_u4_bf16x8(yv);
            }
        } else {
            uint16_t* apply_row =
                static_cast<uint16_t*>(args.out) + static_cast<size_t>(row) * args.output_stride;
            float sum0[kHc] = {0.f, 0.f, 0.f, 0.f};
            float sum1[kHc] = {0.f, 0.f, 0.f, 0.f};
            if (active) {
#pragma unroll
                for (uint32_t h = 0u; h < kHc; ++h) {
                    rv[h] = apply_u4_bf16x8(rv[h], yv, inj[h]);
                    *reinterpret_cast<uint4*>(apply_row + static_cast<size_t>(h) * args.hidden + col) = rv[h];
                    if constexpr (kMode == Tp4OneShotMode::HyperApplyRmsNorm) {
                        accum_sq_u4_bf16x8(rv[h], sum0[h], sum1[h]);
                    }
                }
            }

            if constexpr (kMode == Tp4OneShotMode::HyperApplyRmsNorm) {
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                const float wsum = detail::rms_wave_reduce_sum(sum0[h] + sum1[h]);
                if (lane == 0u) wave_sums[h][wave] = wsum;
            }
            __syncthreads();
            if (wave == 0u) {
#pragma unroll
                for (uint32_t h = 0u; h < kHc; ++h) {
                    float total = lane < num_waves ? wave_sums[h][lane] : 0.0f;
                    total = detail::rms_wave_reduce_sum(total);
                    if (lane == 0u) {
                        s_rescale[h] = detail::rms_needs_scaling(total, args.hidden, args.eps) ? 1u : 0u;
                        s_inv[h] = rsqrtf(total / static_cast<float>(args.hidden) + args.eps);
                    }
                }
            }
            __syncthreads();

            const uint32_t any_rescale = s_rescale[0] | s_rescale[1] | s_rescale[2] | s_rescale[3];
            if (__builtin_expect(any_rescale != 0u, 0)) {
                for (uint32_t h = 0u; h < kHc; ++h) {
                    if (s_rescale[h] == 0u) continue;
                    const float lmax = active ? max_abs_u4_bf16x8(rv[h]) : 0.0f;
                    const float wmax = detail::rms_wave_reduce_max(lmax);
                    if (lane == 0u) wave_sums[0][wave] = wmax;
                    __syncthreads();
                    float max_abs = 0.0f;
                    if (wave == 0u) {
                        float m = lane < num_waves ? wave_sums[0][lane] : 0.0f;
                        m = detail::rms_wave_reduce_max(m);
                        if (lane == 0u) s_scale = detail::rms_scale(m, args.eps);
                    }
                    __syncthreads();
                    max_abs = s_scale;
                    if (isfinite(max_abs) && max_abs > 0.0f) {
                        float ss0 = 0.0f;
                        float ss1 = 0.0f;
                        if (active) accum_scaled_sq_u4_bf16x8(rv[h], max_abs, ss0, ss1);
                        const float ws = detail::rms_wave_reduce_sum(ss0 + ss1);
                        if (lane == 0u) wave_sums[0][wave] = ws;
                        __syncthreads();
                        if (wave == 0u) {
                            float stotal = lane < num_waves ? wave_sums[0][lane] : 0.0f;
                            stotal = detail::rms_wave_reduce_sum(stotal);
                            if (lane == 0u) {
                                const float seps = (args.eps / max_abs) / max_abs;
                                s_inv[h] =
                                    rsqrtf(stotal / static_cast<float>(args.hidden) + seps) / max_abs;
                            }
                        }
                    }
                    __syncthreads();
                }
            }

                if (active) {
                    uint16_t* norm_row =
                        static_cast<uint16_t*>(args.norm_out) +
                        static_cast<size_t>(row) * args.norm_output_stride;
                    const uint16_t* weight_base = static_cast<const uint16_t*>(args.norm_weight);
#pragma unroll
                    for (uint32_t h = 0u; h < kHc; ++h) {
                        const uint4 wv = *reinterpret_cast<const uint4*>(
                            weight_base + static_cast<size_t>(h) * args.hidden + col);
                        *reinterpret_cast<uint4*>(norm_row + static_cast<size_t>(h) * args.hidden + col) =
                            norm_u4_bf16x8(rv[h], wv, s_inv[h]);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256u) void tp_oneshot_rmsnorm_kernel(Tp4OneShotArgs args) {
    if (args.aborted != nullptr) {
        __shared__ uint32_t aborted;
        if (threadIdx.x == 0u)
            aborted = __hip_atomic_load(args.aborted, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        if (aborted != 0u) return;
    }
    detail::rmsnorm_row_body<RmsNormDataType::BF16, RmsNormDataType::BF16,
                             RmsNormDataType::BF16, RmsNormWeightLayout::PER_FEATURE,
                             RmsNormWeightMode::ONE_PLUS>(
        args.out, args.norm_weight, args.norm_out, blockIdx.x, blockIdx.y, args.hidden,
        args.output_stride, args.norm_output_stride, args.eps);
}

}

hipError_t launch_tp4_oneshot_ar_bf16(const Tp4OneShotArgs& args, hipStream_t stream) {
    if ((args.rank_count != 2u && args.rank_count != 4u) ||
        args.self_rank >= args.rank_count || args.rows == 0u || args.rows > 64u ||
        args.hidden == 0u || args.hidden > 4096u || (args.hidden & 7u) != 0u ||
        args.my_inbox == nullptr || args.my_flags == nullptr || args.my_seq == nullptr) {
        return hipErrorInvalidValue;
    }
    const uint32_t peers = args.rank_count - 1u;
    for (uint32_t p = 0u; p < peers; ++p) {
        if (args.peer_inbox[p] == nullptr || args.peer_flags[p] == nullptr) {
            return hipErrorInvalidValue;
        }
    }
    const uint32_t vec8 = args.hidden >> 3u;
    const uint32_t threads = ((vec8 + 31u) & ~31u);
    if (threads == 0u || threads > 512u) return hipErrorInvalidValue;
    const uint32_t grid = args.rows <= 32u ? args.rows : 32u;
    auto dispatch_mode = [&]<bool kHasMoe, uint32_t kRanks>() -> hipError_t {
        switch (args.mode) {
            case Tp4OneShotMode::Plain:
                tp4_oneshot_ar_bf16_kernel<Tp4OneShotMode::Plain, kHasMoe, kRanks>
                    <<<grid, threads, 0, stream>>>(args);
                return hipGetLastError();
            case Tp4OneShotMode::ResidualAdd:
                tp4_oneshot_ar_bf16_kernel<Tp4OneShotMode::ResidualAdd, kHasMoe, kRanks>
                    <<<grid, threads, 0, stream>>>(args);
                return hipGetLastError();
            case Tp4OneShotMode::HyperApply:
                tp4_oneshot_ar_bf16_kernel<Tp4OneShotMode::HyperApply, kHasMoe, kRanks>
                    <<<grid, threads, 0, stream>>>(args);
                return hipGetLastError();
            case Tp4OneShotMode::HyperApplyRmsNorm:
                if (kRanks == 2u || args.rows > 16u) {
                    tp4_oneshot_ar_bf16_kernel<Tp4OneShotMode::HyperApply, kHasMoe, kRanks>
                        <<<grid, threads, 0, stream>>>(args);
                    const hipError_t err = hipGetLastError();
                    if (err != hipSuccess) return err;
                    tp_oneshot_rmsnorm_kernel<<<dim3(args.rows, 4u),
                        detail::rmsnorm_block_size(args.hidden), 0, stream>>>(args);
                } else {
                    tp4_oneshot_ar_bf16_kernel<Tp4OneShotMode::HyperApplyRmsNorm, kHasMoe, kRanks>
                        <<<grid, threads, 0, stream>>>(args);
                }
                return hipGetLastError();
        }
        return hipErrorInvalidValue;
    };
    if (args.rank_count == 2u) {
        return args.has_moe_combine ? dispatch_mode.template operator()<true, 2u>()
                                    : dispatch_mode.template operator()<false, 2u>();
    }
    return args.has_moe_combine ? dispatch_mode.template operator()<true, 4u>()
                                : dispatch_mode.template operator()<false, 4u>();
}

}  // namespace shelf::kernel
