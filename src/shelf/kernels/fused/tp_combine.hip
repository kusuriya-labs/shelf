#include <shelf/kernels/fused/tp_combine.h>
#include <shelf/components/gpu_mcu/generated/verified_sync_ops.h>
#include <shelf/kernels/optimized/detail/rmsnorm_device.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cfloat>
#include <type_traits>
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
    shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();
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
    shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();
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
    shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();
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
    shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();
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
    shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();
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
    shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();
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
    shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();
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
    shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();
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

    if (tid == 0u) {
        s_aborted = shelf::runtime::gpu_mcu::verified::sync::load_u32_acquire_system(args.aborted) != 0u;
    }
    __syncthreads();
    if (s_aborted != 0u) return;

    for (uint32_t row = blockIdx.x; row < args.rows; row += gridDim.x) {
        if (row != blockIdx.x) __syncthreads();
        if (tid == 0u) {
            s_seq = args.my_seq[row] + 1u;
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

        shelf::runtime::gpu_mcu::verified::sync::p2p_send_release_barrier_sys();
        if (tid == 0u) {
            const uint64_t flag_idx =
                ((static_cast<uint64_t>(row) * 4u + slot) * kRanks + args.self_rank) * 16u;
#pragma unroll
            for (uint32_t p = 0u; p < kPeers; ++p) {
                shelf::runtime::gpu_mcu::verified::sync::p2p_publish_epoch32_sys(
                    args.peer_flags[p] + flag_idx, seq);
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
                while (shelf::runtime::gpu_mcu::verified::sync::p2p_observe_epoch32_sys(fptr) != seq) {
                    if ((++spin & 63u) == 0u &&
                        shelf::runtime::gpu_mcu::verified::sync::load_u32_acquire_system(args.aborted) != 0u) {
                        s_aborted = 1u;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                }
                if (s_aborted != 0u) break;
            }
            if (shelf::runtime::gpu_mcu::verified::sync::load_u32_acquire_system(args.aborted) != 0u) {
                s_aborted = 1u;
            }
            if (s_aborted == 0u) {
                args.my_seq[row] = seq;
            }
        }
        __syncthreads();
        if (s_aborted != 0u) return;
        shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();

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

__global__ __launch_bounds__(256u) void tp4_oneshot_ar_bf16_kernel_wide(Tp2WideArArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t vec8 = args.hidden >> 3u;
    const uint64_t row_stride_u4 = vec8;
    const uint64_t slot_stride_u4 = static_cast<uint64_t>(args.max_rows) * row_stride_u4;

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_aborted;

    if (tid == 0u) {
        s_aborted =
            shelf::runtime::gpu_mcu::verified::sync::load_u32_acquire_system(args.aborted) != 0u;
    }
    __syncthreads();
    if (s_aborted != 0u) return;

    for (uint32_t row = blockIdx.x; row < args.rows; row += gridDim.x) {
        if (row != blockIdx.x) __syncthreads();
        if (tid == 0u) {
            s_seq = args.my_seq[row] + 1u;
        }
        __syncthreads();
        const uint32_t seq = s_seq;
        const uint32_t slot = seq & 3u;
        const uint16_t* own_row =
            static_cast<const uint16_t*>(args.data) + static_cast<size_t>(row) * args.stride;
        const uint64_t slot_base_u4 =
            static_cast<uint64_t>(slot) * slot_stride_u4 +
            static_cast<uint64_t>(row) * row_stride_u4;
        uint4* peer_dst = reinterpret_cast<uint4*>(args.peer_inbox) + slot_base_u4;
        for (uint32_t v = tid; v < vec8; v += blockDim.x) {
            peer_dst[v] = *reinterpret_cast<const uint4*>(own_row + (v << 3u));
        }

        shelf::runtime::gpu_mcu::verified::sync::p2p_send_release_barrier_sys();
        if (tid == 0u) {
            const uint64_t flag_idx = (static_cast<uint64_t>(row) * 4u + slot) * 16u;
            shelf::runtime::gpu_mcu::verified::sync::p2p_publish_epoch32_sys(
                args.peer_flags + flag_idx, seq);
            uint32_t spin = 0u;
            uint32_t* fptr = args.my_flags + flag_idx;
            while (shelf::runtime::gpu_mcu::verified::sync::p2p_observe_epoch32_sys(fptr) != seq) {
                if ((++spin & 63u) == 0u &&
                    shelf::runtime::gpu_mcu::verified::sync::load_u32_acquire_system(args.aborted) != 0u) {
                    s_aborted = 1u;
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
            if (shelf::runtime::gpu_mcu::verified::sync::load_u32_acquire_system(args.aborted) != 0u) {
                s_aborted = 1u;
            }
            if (s_aborted == 0u) {
                args.my_seq[row] = seq;
            }
        }
        __syncthreads();
        if (s_aborted != 0u) return;
        shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();

        uint16_t* dst_row =
            static_cast<uint16_t*>(args.data) + static_cast<size_t>(row) * args.stride;
        const volatile uint32_t* my_inbox32 =
            reinterpret_cast<const volatile uint32_t*>(args.my_inbox);
        for (uint32_t v = tid; v < vec8; v += blockDim.x) {
            float yv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const uint4 own_v = *reinterpret_cast<const uint4*>(dst_row + (v << 3u));
            const uint64_t off32 = (slot_base_u4 + v) * 4u;
            uint4 pv;
            pv.x = my_inbox32[off32 + 0u];
            pv.y = my_inbox32[off32 + 1u];
            pv.z = my_inbox32[off32 + 2u];
            pv.w = my_inbox32[off32 + 3u];
            add_u4_bf16x8(own_v, yv);
            add_u4_bf16x8(pv, yv);
            *reinterpret_cast<uint4*>(dst_row + (v << 3u)) = pack_u4_bf16x8(yv);
        }
    }
}

}

hipError_t launch_tp4_oneshot_ar_bf16(const Tp4OneShotArgs& args, hipStream_t stream) {
    if ((args.rank_count != 2u && args.rank_count != 4u) ||
        args.self_rank >= args.rank_count || args.rows == 0u || args.rows > 64u ||
        args.hidden == 0u || args.hidden > 4096u || (args.hidden & 7u) != 0u ||
        args.aborted == nullptr || args.my_inbox == nullptr || args.my_flags == nullptr ||
        args.my_seq == nullptr) {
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
                tp4_oneshot_ar_bf16_kernel<Tp4OneShotMode::HyperApplyRmsNorm, kHasMoe, kRanks>
                    <<<grid, threads, 0, stream>>>(args);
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

hipError_t launch_tp2_wide_ar_bf16(const Tp2WideArArgs& args, hipStream_t stream) {
    if (args.self_rank >= 2u || args.rows == 0u || args.rows > args.max_rows ||
        args.hidden == 0u || (args.hidden & 7u) != 0u || args.stride < args.hidden ||
        args.my_inbox == nullptr || args.peer_inbox == nullptr ||
        args.my_flags == nullptr || args.peer_flags == nullptr ||
        args.my_seq == nullptr || args.aborted == nullptr || args.data == nullptr) {
        return hipErrorInvalidValue;
    }
    const uint32_t grid = args.rows <= 32u ? args.rows : 32u;
    tp4_oneshot_ar_bf16_kernel_wide<<<grid, 256u, 0, stream>>>(args);
    return hipGetLastError();
}

namespace {

constexpr uint32_t kTwoShotThreads = 256u;
constexpr uint32_t kTwoShotMaxSpin = 1u << 23u;

__device__ __forceinline__ uint64_t ti8_flag_offset(uint32_t parity, uint32_t stage, uint32_t tile) {
    return (static_cast<uint64_t>((parity * 3u + stage) * kTp4TwoShotMaxTiles) + tile) *
           kTp4TwoShotFlagStride;
}

__device__ __forceinline__ uint16_t ti8_scale(float peak, float divisor) {
    const uint16_t bits = f32_to_bf16(peak / divisor);
    return bits == 0u ? 1u : bits;
}

__device__ __forceinline__ float ti8_reciprocal(float scale) {
    return scale < FLT_MIN ? 1.0f / (scale * 0x1p32f) : 1.0f / scale;
}

__device__ __forceinline__ int32_t ti8_round(float x, float scale, float inv) {
    return static_cast<int32_t>(rintf((scale < FLT_MIN ? x * 0x1p32f : x) * inv));
}

__device__ __forceinline__ void ti8_encode_vec8_q10(const float (&v)[8], uint2& c01_out,
                                                    uint32_t& c2_out) {
    bool has_nf = false;
    uint32_t nf_idx = 0u;
    float m1 = -1.0f;
    uint32_t i1 = 0u;
    float m2 = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const float x = v[i];
        if (!isfinite(x)) {
            if (!has_nf) {
                has_nf = true;
                nf_idx = i;
            }
        } else {
            const float a = fabsf(x);
            if (a > m1) {
                if (m1 > m2) m2 = m1;
                m1 = a;
                i1 = i;
            } else if (a > m2) {
                m2 = a;
            }
        }
    }
    if (!has_nf && !(m1 > 6.0f * m2 && m1 > 0.0f)) {
        const float amax = m1 > 0.0f ? m1 : 0.0f;
        const uint16_t m15 = ti8_scale(amax, 508.0f);
        const float s = bf16_to_f32(m15);
        const float inv = ti8_reciprocal(s);
        uint32_t q[8];
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            int32_t qi = ti8_round(v[i], s, inv);
            qi = qi < -511 ? -511 : (qi > 511 ? 511 : qi);
            q[i] = static_cast<uint32_t>(qi) & 0x3FFu;
        }
        const uint32_t w0 = q[0] | (q[1] << 10u) | (q[2] << 20u) | ((m15 & 3u) << 30u);
        const uint32_t w1 = q[3] | (q[4] << 10u) | (q[5] << 20u) | (((m15 >> 2u) & 3u) << 30u);
        const uint32_t w2 = q[6] | (q[7] << 10u) | ((m15 >> 4u) << 20u);
        c01_out = make_uint2(w0, w1);
        c2_out = w2;
        return;
    }

    const uint32_t sel_idx = has_nf ? nf_idx : i1;
    const float sel_val = v[sel_idx];
    const uint32_t sel_u = __float_as_uint(sel_val);
    const uint32_t fp21 = (!has_nf && (sel_u & 0x7FFFFFFFu) < 0x7F7FFBFFu)
        ? ((sel_u + 0x400u) >> 11u)
        : (sel_u >> 11u);

    const float amax_rest = has_nf ? (m1 > 0.0f ? m1 : 0.0f) : m2;
    const float qdiv = has_nf ? 125.0f : 126.0f;
    const uint16_t m15 = ti8_scale(amax_rest, qdiv);
    const float s = bf16_to_f32(m15);
    const float inv = ti8_reciprocal(s);
    const int32_t lim = has_nf ? 126 : 127;
    uint32_t q7[7];
    uint32_t pos = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (i == sel_idx) continue;
        int32_t qi = 0;
        if (has_nf && isnan(v[i])) {
            qi = -128;
        } else if (has_nf && isinf(v[i])) {
            qi = v[i] > 0.0f ? 127 : -127;
        } else {
            qi = ti8_round(v[i], s, inv);
            qi = qi < -lim ? -lim : (qi > lim ? lim : qi);
        }
        q7[pos++] = static_cast<uint32_t>(qi) & 0xFFu;
    }
    const uint32_t w0 = q7[0] | (q7[1] << 8u) | (q7[2] << 16u) | (q7[3] << 24u);
    const uint32_t w1 = q7[4] | (q7[5] << 8u) | (q7[6] << 16u) | ((m15 & 0xFFu) << 24u);
    const uint32_t w2 = ((m15 >> 8u) & 0x7Fu) | (sel_idx << 7u) | (fp21 << 10u) | 0x80000000u;
    c01_out = make_uint2(w0, w1);
    c2_out = w2;
}

__device__ __forceinline__ void ti8_decode_vec8_q10(uint2 c01, uint32_t c2, float (&v)[8]) {
    if ((c2 & 0x80000000u) == 0u) {
        const uint32_t m15 =
            (c01.x >> 30u) | (((c01.y >> 30u) & 3u) << 2u) | (((c2 >> 20u) & 0x7FFu) << 4u);
        const float s = bf16_to_f32(static_cast<uint16_t>(m15));
        const uint32_t raw[8] = {
            c01.x & 0x3FFu,
            (c01.x >> 10u) & 0x3FFu,
            (c01.x >> 20u) & 0x3FFu,
            c01.y & 0x3FFu,
            (c01.y >> 10u) & 0x3FFu,
            (c01.y >> 20u) & 0x3FFu,
            c2 & 0x3FFu,
            (c2 >> 10u) & 0x3FFu,
        };
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const int32_t c = static_cast<int32_t>(raw[i] << 22u) >> 22;
            v[i] = __fmul_rn(static_cast<float>(c), s);
        }
        return;
    }

    const uint32_t m15 = (c01.y >> 24u) | ((c2 & 0x7Fu) << 8u);
    const float s = bf16_to_f32(static_cast<uint16_t>(m15));
    const uint32_t sel_idx = (c2 >> 7u) & 7u;
    const uint32_t fp21 = (c2 >> 10u) & 0x1FFFFFu;
    const float sel_val = __uint_as_float(fp21 << 11u);
    const bool has_nf = !isfinite(sel_val);
    const uint32_t raw[7] = {
        c01.x & 0xFFu,
        (c01.x >> 8u) & 0xFFu,
        (c01.x >> 16u) & 0xFFu,
        (c01.x >> 24u) & 0xFFu,
        c01.y & 0xFFu,
        (c01.y >> 8u) & 0xFFu,
        (c01.y >> 16u) & 0xFFu,
    };
    uint32_t pos = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (i == sel_idx) {
            v[i] = sel_val;
        } else {
            const int32_t c = static_cast<int32_t>(raw[pos++] << 24u) >> 24;
            if (has_nf && c == -128) {
                v[i] = __uint_as_float(0x7FC00000u);
            } else if (has_nf && c == 127) {
                v[i] = __uint_as_float(0x7F800000u);
            } else if (has_nf && c == -127) {
                v[i] = __uint_as_float(0xFF800000u);
            } else {
                v[i] = __fmul_rn(static_cast<float>(c), s);
            }
        }
    }
}

__device__ __forceinline__ bool ti8_wait_flag(uint32_t* my_flag, uint32_t seq, uint32_t* aborted,
                                              uint32_t& s_aborted) {
    if (threadIdx.x == 0u) {
        uint32_t spin = 0u;
        if (shelf::runtime::gpu_mcu::verified::sync::p2p_abort_observed_sys(aborted))
            s_aborted = 1u;
        while (!s_aborted &&
               shelf::runtime::gpu_mcu::verified::sync::p2p_observe_epoch32_sys(my_flag) != seq) {
            ++spin;
            if ((spin & 63u) == 0u &&
                shelf::runtime::gpu_mcu::verified::sync::p2p_abort_observed_sys(aborted)) {
                s_aborted = 1u;
                break;
            }
            if (spin >= kTwoShotMaxSpin) {
                shelf::runtime::gpu_mcu::verified::sync::p2p_publish_abort_sys(aborted);
                s_aborted = 1u;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        if (!s_aborted) {
            shelf::runtime::gpu_mcu::verified::sync::p2p_publish_epoch32_sys(my_flag, 0u);
        }
    }
    __syncthreads();
    if (s_aborted != 0u) return false;
    shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();
    return true;
}

template <typename ArgsT>
__device__ __forceinline__ void ti8_prepare_moe_row(
    const ArgsT& args, uint32_t row, uint32_t tid,
    int32_t (&s_row)[16], float (&s_weight)[16], float& s_gate) {
    if (tid == 0u) {
        float gate = 0.0f;
        if (args.moe_shared_output != nullptr) {
            const size_t goff = static_cast<size_t>(row) * args.moe_shared_gate_row_stride;
            if (args.moe_gate_bf16) {
                gate = bf16_to_f32(static_cast<const uint16_t*>(args.moe_shared_gate_weight)[goff]);
            } else {
                gate = static_cast<const float*>(args.moe_shared_gate_weight)[goff];
            }
            if (args.moe_gate_sigmoid) gate = 1.0f / (1.0f + __expf(-gate));
        }
        s_gate = gate;
    }
    if (args.moe_include_experts) {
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
}

template <typename ArgsT>
__device__ __forceinline__ uint4 ti8_compute_moe_vec8(
    const ArgsT& args, uint32_t row, uint32_t col,
    const int32_t (&s_row)[16], const float (&s_weight)[16], float gate) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (args.moe_include_experts) {
        const uint16_t* expert_out = static_cast<const uint16_t*>(args.moe_expert_output);
        const uint32_t top_k = args.moe_top_k;
        const uint32_t estride = args.moe_expert_row_stride;
        for (uint32_t j = 0u; j < top_k; ++j) {
            const int32_t r = s_row[j];
            if (static_cast<uint32_t>(r) >= args.moe_expert_rows) continue;
            const uint4 v = *reinterpret_cast<const uint4*>(
                expert_out + static_cast<size_t>(r) * estride + col);
            fma_u4_bf16x8(v, s_weight[j], acc);
        }
    }
    if (args.moe_shared_output != nullptr) {
        const uint4 sv = *reinterpret_cast<const uint4*>(
            static_cast<const uint16_t*>(args.moe_shared_output) +
            static_cast<size_t>(row) * args.moe_shared_row_stride + col);
        fma_u4_bf16x8(sv, gate, acc);
    }
    return pack_u4_bf16x8(acc);
}

__device__ __forceinline__ void tp_store_pair(void* ptr, uint64_t offset, uint64_t plane,
                                              const float (&v)[8]) {
    auto* dst = static_cast<float4*>(ptr);
    dst[offset] = make_float4(v[0], v[1], v[2], v[3]);
    dst[offset + plane] = make_float4(v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ void tp_load_pair(const void* ptr, uint64_t offset, uint64_t plane,
                                             float (&v)[8]) {
    const auto* src = static_cast<const float4*>(ptr);
    const float4 a = src[offset];
    const float4 b = src[offset + plane];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ void ti8_decode_sum_vec8(
    const Tp4TwoShotTi8Args& args, uint64_t offset, uint64_t plane, float (&sum)[8]) {
    float v_self[8];
    float v_cross[8];
    if (args.fp32_exchange) {
        tp_load_pair(args.my_s1_recv, offset, plane, v_self);
        tp_load_pair(args.my_s2_recv, offset, plane, v_cross);
    } else {
        const auto decode = [&](const void* p, float (&v)[8]) {
            const auto* words = static_cast<const uint2*>(p);
            const auto* tail = reinterpret_cast<const uint32_t*>(words + plane);
            ti8_decode_vec8_q10(words[offset], tail[offset], v);
        };
        decode(args.my_s2_self, v_self);
        decode(args.my_s2_recv, v_cross);
    }
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        sum[i] = args.is_sw0 != 0u ? __fadd_rn(v_self[i], v_cross[i])
                                   : __fadd_rn(v_cross[i], v_self[i]);
    }
}

template <Tp4OneShotMode kMode, typename ArgsT>
__device__ __forceinline__ void ti8_apply_epilogue_rows(
    const ArgsT& args, const void* src_buf, uint32_t dst_row_base,
    uint32_t local_r0, uint32_t local_r1, float (&wave_sums)[8], float& s_inv,
    uint32_t& s_rescale, float& s_scale, uint64_t plane = 0ull) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t vec8_per_row = args.hidden >> 3u;
    auto load_src_f32 = [&](uint32_t lr, uint32_t v, float (&yv)[8]) {
        const uint64_t offset = static_cast<uint64_t>(lr) * vec8_per_row + v;
        if constexpr (std::is_same_v<ArgsT, Tp2IntraArArgs>) {
            const uint32_t row = dst_row_base + lr;
            const uint4* own_row = reinterpret_cast<const uint4*>(
                static_cast<const uint16_t*>(args.own) +
                static_cast<uint64_t>(row) * args.own_stride);
            const uint4 peer = static_cast<const uint4*>(src_buf)[offset];
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) yv[k] = 0.0f;
            const bool rank0 = args.self_rank == 0u;
            add_u4_bf16x8(rank0 ? own_row[v] : peer, yv);
            add_u4_bf16x8(rank0 ? peer : own_row[v], yv);
        } else {
            tp_load_pair(src_buf, offset, plane, yv);
        }
    };
    if constexpr (kMode == Tp4OneShotMode::Plain) {
        uint16_t* plain_base = static_cast<uint16_t*>(args.plain_out);
        for (uint32_t lr = local_r0; lr < local_r1; ++lr) {
            const uint32_t row = dst_row_base + lr;
            uint4* drow = reinterpret_cast<uint4*>(plain_base + static_cast<uint64_t>(row) * args.own_stride);
            for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                float acc[8];
                load_src_f32(lr, v, acc);
                drow[v] = pack_u4_bf16x8(acc);
            }
        }
    } else if constexpr (kMode == Tp4OneShotMode::ResidualAdd) {
        const uint16_t* raw_base = static_cast<const uint16_t*>(args.raw);
        uint16_t* out_base = static_cast<uint16_t*>(args.out);
        for (uint32_t lr = local_r0; lr < local_r1; ++lr) {
            const uint32_t row = dst_row_base + lr;
            const uint4* rrow = reinterpret_cast<const uint4*>(
                raw_base + static_cast<uint64_t>(row) * args.raw_stride);
            uint4* orow = reinterpret_cast<uint4*>(
                out_base + static_cast<uint64_t>(row) * args.output_stride);
            for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                float acc[8];
                load_src_f32(lr, v, acc);
                add_u4_bf16x8(rrow[v], acc);
                orow[v] = pack_u4_bf16x8(acc);
            }
        }
    } else if constexpr (kMode == Tp4OneShotMode::HyperApply) {
        const uint16_t* raw_base = static_cast<const uint16_t*>(args.raw);
        const uint16_t* inj_base = static_cast<const uint16_t*>(args.injection);
        uint16_t* out_base = static_cast<uint16_t*>(args.out);
        for (uint32_t lr = local_r0; lr < local_r1; ++lr) {
            const uint32_t row = dst_row_base + lr;
            const uint16_t* raw_row = raw_base + static_cast<uint64_t>(row) * args.raw_stride;
            const uint16_t* inj_row = inj_base + static_cast<uint64_t>(row) * args.injection_stride;
            uint16_t* out_row = out_base + static_cast<uint64_t>(row) * args.output_stride;
            for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                float yv[8];
                load_src_f32(lr, v, yv);
                const uint32_t col = v << 3u;
                for (uint32_t h = 0u; h < args.hc; ++h) {
                    const float inj = bf16_to_f32(inj_row[h]);
                    const uint64_t hoff = static_cast<uint64_t>(h) * args.hidden + col;
                    const uint4 rv = *reinterpret_cast<const uint4*>(raw_row + hoff);
                    *reinterpret_cast<uint4*>(out_row + hoff) = apply_u4_bf16x8(rv, yv, inj);
                }
            }
        }
    } else {
        if constexpr (std::is_same_v<ArgsT, Tp2IntraArArgs>) {
            if (args.hidden > 4096u) {
                ti8_apply_epilogue_rows<Tp4OneShotMode::HyperApply>(
                    args, src_buf, dst_row_base, local_r0, local_r1, wave_sums,
                    s_inv, s_rescale, s_scale, plane);
                __syncthreads();
                for (uint32_t lr = local_r0; lr < local_r1; ++lr) {
                    for (uint32_t h = 0u; h < args.hc; ++h) {
                        detail::rmsnorm_row_body<RmsNormDataType::BF16, RmsNormDataType::BF16,
                            RmsNormDataType::BF16, RmsNormWeightLayout::PER_FEATURE,
                            RmsNormWeightMode::ONE_PLUS>(
                            args.out, args.norm_weight, args.norm_out, dst_row_base + lr, h,
                            args.hidden, args.output_stride, args.norm_output_stride, args.eps);
                    }
                }
            } else {
                const uint32_t step = kTwoShotThreads << 2u;
                const uint32_t c0 = tid << 2u;
                const uint32_t c1 = c0 + step;
                const uint32_t c2 = c1 + step;
                const uint32_t c3 = c2 + step;
                const bool a0 = c0 < args.hidden;
                const bool a1 = c1 < args.hidden;
                const bool a2 = c2 < args.hidden;
                const bool a3 = c3 < args.hidden;
                const bool rank0 = args.self_rank == 0u;
                const detail::bf16* own_base = static_cast<const detail::bf16*>(args.own);
                const detail::bf16* peer_base = static_cast<const detail::bf16*>(src_buf);
                const detail::bf16* raw_base = static_cast<const detail::bf16*>(args.raw);
                const uint16_t* inj_base = static_cast<const uint16_t*>(args.injection);
                const detail::bf16* weight_base = static_cast<const detail::bf16*>(args.norm_weight);
                detail::bf16* out_base = static_cast<detail::bf16*>(args.out);
                detail::bf16* norm_base = static_cast<detail::bf16*>(args.norm_out);
                auto sum_pair4 = [&](const detail::bf16* own_row, const detail::bf16* peer_row,
                                     uint32_t col) -> detail::RmsF32x4 {
                    const detail::RmsF32x4 v0 =
                        detail::rms_load_bf16_x4((rank0 ? own_row : peer_row) + col);
                    const detail::RmsF32x4 v1 =
                        detail::rms_load_bf16_x4((rank0 ? peer_row : own_row) + col);
                    return detail::RmsF32x4{v0.x0 + v1.x0, v0.x1 + v1.x1, v0.x2 + v1.x2,
                                            v0.x3 + v1.x3};
                };
                for (uint32_t lr = local_r0; lr < local_r1; ++lr) {
                    const uint32_t row = dst_row_base + lr;
                    const detail::bf16* own_row =
                        own_base + static_cast<uint64_t>(row) * args.own_stride;
                    const detail::bf16* peer_row =
                        peer_base + static_cast<uint64_t>(lr) * args.hidden;
                    detail::RmsF32x4 y0{};
                    detail::RmsF32x4 y1{};
                    detail::RmsF32x4 y2{};
                    detail::RmsF32x4 y3{};
                    if (a0) y0 = sum_pair4(own_row, peer_row, c0);
                    if (a1) y1 = sum_pair4(own_row, peer_row, c1);
                    if (a2) y2 = sum_pair4(own_row, peer_row, c2);
                    if (a3) y3 = sum_pair4(own_row, peer_row, c3);
                    const detail::bf16* raw_row =
                        raw_base + static_cast<uint64_t>(row) * args.raw_stride;
                    const uint16_t* inj_row =
                        inj_base + static_cast<uint64_t>(row) * args.injection_stride;
                    detail::bf16* apply_row =
                        out_base + static_cast<uint64_t>(row) * args.output_stride;
                    detail::bf16* norm_row =
                        norm_base + static_cast<uint64_t>(row) * args.norm_output_stride;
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
            }
            return;
        }
        const uint16_t* raw_base = static_cast<const uint16_t*>(args.raw);
        const uint16_t* inj_base = static_cast<const uint16_t*>(args.injection);
        const uint16_t* weight_base = static_cast<const uint16_t*>(args.norm_weight);
        uint16_t* out_base = static_cast<uint16_t*>(args.out);
        uint16_t* norm_base = static_cast<uint16_t*>(args.norm_out);
        const bool fast_cache = vec8_per_row <= (2u * kTwoShotThreads);
        for (uint32_t lr = local_r0; lr < local_r1; ++lr) {
            const uint32_t row = dst_row_base + lr;
            const uint16_t* raw_row = raw_base + static_cast<uint64_t>(row) * args.raw_stride;
            const uint16_t* inj_row = inj_base + static_cast<uint64_t>(row) * args.injection_stride;
            uint16_t* out_row = out_base + static_cast<uint64_t>(row) * args.output_stride;
            uint16_t* norm_row = norm_base + static_cast<uint64_t>(row) * args.norm_output_stride;
            float yf0[8];
            float yf1[8];
            if (fast_cache) {
                if (tid < vec8_per_row) load_src_f32(lr, tid, yf0);
                if (tid + kTwoShotThreads < vec8_per_row) load_src_f32(lr, tid + kTwoShotThreads, yf1);
            }
            for (uint32_t h = 0u; h < args.hc; ++h) {
                const float inj = bf16_to_f32(inj_row[h]);
                const uint64_t h_off = static_cast<uint64_t>(h) * args.hidden;
                float sum0 = 0.0f;
                float sum1 = 0.0f;
                uint4 ac0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 ac1 = make_uint4(0u, 0u, 0u, 0u);
                if (fast_cache) {
                    if (tid < vec8_per_row) {
                        const uint32_t col = tid << 3u;
                        const uint4 rv = *reinterpret_cast<const uint4*>(raw_row + h_off + col);
                        ac0 = apply_u4_bf16x8(rv, yf0, inj);
                        *reinterpret_cast<uint4*>(out_row + h_off + col) = ac0;
                        accum_sq_u4_bf16x8(ac0, sum0, sum1);
                    }
                    if (tid + kTwoShotThreads < vec8_per_row) {
                        const uint32_t col = (tid + kTwoShotThreads) << 3u;
                        const uint4 rv = *reinterpret_cast<const uint4*>(raw_row + h_off + col);
                        ac1 = apply_u4_bf16x8(rv, yf1, inj);
                        *reinterpret_cast<uint4*>(out_row + h_off + col) = ac1;
                        accum_sq_u4_bf16x8(ac1, sum0, sum1);
                    }
                } else {
                    for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                        const uint32_t col = v << 3u;
                        float yv[8];
                        load_src_f32(lr, v, yv);
                        const uint4 rv = *reinterpret_cast<const uint4*>(raw_row + h_off + col);
                        const uint4 av = apply_u4_bf16x8(rv, yv, inj);
                        *reinterpret_cast<uint4*>(out_row + h_off + col) = av;
                        accum_sq_u4_bf16x8(av, sum0, sum1);
                    }
                }
                const float wsum = detail::rms_wave_reduce_sum(sum0 + sum1);
                if (lane == 0u) wave_sums[wave] = wsum;
                __syncthreads();
                if (wave == 0u) {
                    float total = lane < 8u ? wave_sums[lane] : 0.0f;
                    total = detail::rms_wave_reduce_sum(total);
                    if (lane == 0u) {
                        s_rescale = detail::rms_needs_scaling(total, args.hidden, args.eps) ? 1u : 0u;
                        s_inv = rsqrtf(total / static_cast<float>(args.hidden) + args.eps);
                    }
                }
                __syncthreads();
                if (__builtin_expect(s_rescale != 0u, 0)) {
                    float lmax = 0.0f;
                    if (fast_cache) {
                        if (tid < vec8_per_row) lmax = fmaxf(lmax, max_abs_u4_bf16x8(ac0));
                        if (tid + kTwoShotThreads < vec8_per_row) lmax = fmaxf(lmax, max_abs_u4_bf16x8(ac1));
                    } else {
                        for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                            const uint4 av = *reinterpret_cast<const uint4*>(out_row + h_off + (v << 3u));
                            lmax = fmaxf(lmax, max_abs_u4_bf16x8(av));
                        }
                    }
                    const float wmax = detail::rms_wave_reduce_max(lmax);
                    if (lane == 0u) wave_sums[wave] = wmax;
                    __syncthreads();
                    if (wave == 0u) {
                        float m = lane < 8u ? wave_sums[lane] : 0.0f;
                        m = detail::rms_wave_reduce_max(m);
                        if (lane == 0u) s_scale = detail::rms_scale(m, args.eps);
                    }
                    __syncthreads();
                    const float max_abs = s_scale;
                    if (isfinite(max_abs) && max_abs > 0.0f) {
                        float ss0 = 0.0f;
                        float ss1 = 0.0f;
                        if (fast_cache) {
                            if (tid < vec8_per_row) accum_scaled_sq_u4_bf16x8(ac0, max_abs, ss0, ss1);
                            if (tid + kTwoShotThreads < vec8_per_row)
                                accum_scaled_sq_u4_bf16x8(ac1, max_abs, ss0, ss1);
                        } else {
                            for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                                const uint4 av = *reinterpret_cast<const uint4*>(out_row + h_off + (v << 3u));
                                accum_scaled_sq_u4_bf16x8(av, max_abs, ss0, ss1);
                            }
                        }
                        const float ws = detail::rms_wave_reduce_sum(ss0 + ss1);
                        if (lane == 0u) wave_sums[wave] = ws;
                        __syncthreads();
                        if (wave == 0u) {
                            float stotal = lane < 8u ? wave_sums[lane] : 0.0f;
                            stotal = detail::rms_wave_reduce_sum(stotal);
                            if (lane == 0u) {
                                const float seps = (args.eps / max_abs) / max_abs;
                                s_inv = rsqrtf(stotal / static_cast<float>(args.hidden) + seps) / max_abs;
                            }
                        }
                    }
                    __syncthreads();
                }
                const float inv = s_inv;
                if (fast_cache) {
                    if (tid < vec8_per_row) {
                        const uint32_t col = tid << 3u;
                        const uint4 wv = *reinterpret_cast<const uint4*>(weight_base + h_off + col);
                        *reinterpret_cast<uint4*>(norm_row + h_off + col) = norm_u4_bf16x8(ac0, wv, inv);
                    }
                    if (tid + kTwoShotThreads < vec8_per_row) {
                        const uint32_t col = (tid + kTwoShotThreads) << 3u;
                        const uint4 wv = *reinterpret_cast<const uint4*>(weight_base + h_off + col);
                        *reinterpret_cast<uint4*>(norm_row + h_off + col) = norm_u4_bf16x8(ac1, wv, inv);
                    }
                } else {
                    for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                        const uint32_t col = v << 3u;
                        const uint4 av = *reinterpret_cast<const uint4*>(out_row + h_off + col);
                        const uint4 wv = *reinterpret_cast<const uint4*>(weight_base + h_off + col);
                        *reinterpret_cast<uint4*>(norm_row + h_off + col) = norm_u4_bf16x8(av, wv, inv);
                    }
                }
            }
        }
    }
}

template <Tp4OneShotMode kMode, bool kHasMoe>
__global__ __launch_bounds__(kTwoShotThreads) void tp4_twoshot_ti8_ar_bf16_kernel(
    const Tp4TwoShotTi8Args args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t b = blockIdx.x;
    const uint32_t tiles = gridDim.x;

    __shared__ uint32_t s_aborted;
    __shared__ float wave_sums[8];
    __shared__ float s_inv;
    __shared__ uint32_t s_rescale;
    __shared__ float s_scale;
    __shared__ int32_t s_row[16];
    __shared__ float s_weight[16];
    __shared__ float s_gate;
    __shared__ uint32_t s_bounds[6];
    __shared__ alignas(Tp4TwoShotTi8Args) uint8_t s_args_bytes[sizeof(Tp4TwoShotTi8Args)];
    {
        const auto* src_b = reinterpret_cast<const uint8_t*>(&args);
        for (uint32_t i = tid; i < sizeof(Tp4TwoShotTi8Args); i += kTwoShotThreads) {
            s_args_bytes[i] = src_b[i];
        }
    }
    const auto& s_args = *reinterpret_cast<const Tp4TwoShotTi8Args*>(s_args_bytes);
    if (tid == 0u) {
        s_aborted = 0u;
        const uint32_t rows0 = args.rows >> 1u;
        const uint32_t rows1 = args.rows - rows0;
        const uint32_t my_half_rows = args.half_owner == 0u ? rows0 : rows1;
        const uint32_t peer_half_rows = args.half_owner == 0u ? rows1 : rows0;
        s_bounds[0] = args.half_owner == 0u ? 0u : rows0;
        s_bounds[1] = args.half_owner == 0u ? rows0 : 0u;
        s_bounds[2] = static_cast<uint32_t>((static_cast<uint64_t>(my_half_rows) * b) / tiles);
        s_bounds[3] = static_cast<uint32_t>((static_cast<uint64_t>(my_half_rows) * (b + 1u)) / tiles);
        s_bounds[4] = static_cast<uint32_t>((static_cast<uint64_t>(peer_half_rows) * b) / tiles);
        s_bounds[5] = static_cast<uint32_t>((static_cast<uint64_t>(peer_half_rows) * (b + 1u)) / tiles);
    }
    __syncthreads();

    {
        const uint32_t peer_half_base = s_bounds[1];
        const uint32_t peer_r0 = s_bounds[4];
        const uint32_t peer_r1 = s_bounds[5];
        const uint32_t vec8_per_row = s_args.hidden >> 3u;
        uint4* intra_s1 = static_cast<uint4*>(s_args.intra_s1_recv);
        for (uint32_t lr = peer_r0; lr < peer_r1; ++lr) {
            const uint32_t row = peer_half_base + lr;
            uint4* dst = intra_s1 + static_cast<uint64_t>(lr) * vec8_per_row;
            if constexpr (kHasMoe) {
                if (lr != peer_r0) __syncthreads();
                ti8_prepare_moe_row(s_args, row, tid, s_row, s_weight, s_gate);
                const float gate = s_gate;
                for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                    dst[v] = ti8_compute_moe_vec8(s_args, row, v << 3u, s_row, s_weight, gate);
                }
            } else {
                const uint4* src = reinterpret_cast<const uint4*>(
                    static_cast<const uint16_t*>(s_args.own) +
                    static_cast<uint64_t>(row) * s_args.own_stride);
                for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                    dst[v] = src[v];
                }
            }
        }
    }
    shelf::runtime::gpu_mcu::verified::sync::p2p_send_release_barrier_sys();
    if (tid == 0u) {
        shelf::runtime::gpu_mcu::verified::sync::p2p_publish_epoch32_sys(
            s_args.intra_flags + ti8_flag_offset(s_args.parity, 0u, b), s_args.seq);
    }
    if (!ti8_wait_flag(s_args.my_flags + ti8_flag_offset(s_args.parity, 0u, b), s_args.seq,
                       s_args.aborted, s_aborted)) {
        return;
    }

    {
        const uint32_t rows0 = s_args.rows >> 1u;
        const uint32_t my_half_rows = s_args.half_owner == 0u ? rows0 : (s_args.rows - rows0);
        const uint32_t my_half_base = s_bounds[0];
        const uint32_t my_r0 = s_bounds[2];
        const uint32_t my_r1 = s_bounds[3];
        const uint32_t vec8_per_row = s_args.hidden >> 3u;
        const uint64_t wire_plane1_off = static_cast<uint64_t>(my_half_rows) * vec8_per_row * 8ull;

        const uint4* my_s1 = static_cast<const uint4*>(s_args.my_s1_recv);

        for (uint32_t lr = my_r0; lr < my_r1; ++lr) {
            const uint32_t row = my_half_base + lr;
            if constexpr (kHasMoe) {
                if (lr != my_r0) __syncthreads();
                ti8_prepare_moe_row(s_args, row, tid, s_row, s_weight, s_gate);
            }
            const float gate = kHasMoe ? s_gate : 0.0f;
            const uint4* own_row = kHasMoe
                ? nullptr
                : reinterpret_cast<const uint4*>(
                      static_cast<const uint16_t*>(s_args.own) +
                      static_cast<uint64_t>(row) * s_args.own_stride);
            const uint4* s1_row = my_s1 + static_cast<uint64_t>(lr) * vec8_per_row;
            const uint64_t row_vbase = static_cast<uint64_t>(lr) * vec8_per_row;
            for (uint32_t v_idx = tid; v_idx < vec8_per_row; v_idx += kTwoShotThreads) {
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const uint4 own_v = kHasMoe
                    ? ti8_compute_moe_vec8(s_args, row, v_idx << 3u, s_row, s_weight, gate)
                    : own_row[v_idx];
                add_u4_bf16x8(own_v, acc);
                add_u4_bf16x8(s1_row[v_idx], acc);
                if (s_args.fp32_exchange) {
                    const uint64_t plane = wire_plane1_off / sizeof(uint2);
                    tp_store_pair(s_args.cross_s2_recv, row_vbase + v_idx, plane, acc);
                    tp_store_pair(s_args.my_s1_recv, row_vbase + v_idx, plane, acc);
                    continue;
                }
                uint2 c01{};
                uint32_t c2 = 0u;
                ti8_encode_vec8_q10(acc, c01, c2);
                static_cast<uint2*>(s_args.cross_s2_recv)[row_vbase + v_idx] = c01;
                reinterpret_cast<uint32_t*>(
                    static_cast<uint8_t*>(s_args.cross_s2_recv) + wire_plane1_off)
                    [row_vbase + v_idx] = c2;
                static_cast<uint2*>(s_args.my_s2_self)[row_vbase + v_idx] = c01;
                reinterpret_cast<uint32_t*>(
                    static_cast<uint8_t*>(s_args.my_s2_self) + wire_plane1_off)
                    [row_vbase + v_idx] = c2;
            }
        }
    }
    shelf::runtime::gpu_mcu::verified::sync::p2p_send_release_barrier_sys();
    if (tid == 0u) {
        shelf::runtime::gpu_mcu::verified::sync::p2p_publish_epoch32_sys(
            s_args.cross_flags + ti8_flag_offset(s_args.parity, 1u, b), s_args.seq);
    }
    if (!ti8_wait_flag(s_args.my_flags + ti8_flag_offset(s_args.parity, 1u, b), s_args.seq,
                       s_args.aborted, s_aborted)) {
        return;
    }

    {
        const uint32_t rows0 = s_args.rows >> 1u;
        const uint32_t my_half_rows = s_args.half_owner == 0u ? rows0 : (s_args.rows - rows0);
        const uint32_t my_r0 = s_bounds[2];
        const uint32_t my_r1 = s_bounds[3];
        const uint32_t vec8_per_row = s_args.hidden >> 3u;
        const uint64_t plane = static_cast<uint64_t>(my_half_rows) * vec8_per_row;
        for (uint32_t lr = my_r0; lr < my_r1; ++lr) {
            for (uint32_t v_idx = tid; v_idx < vec8_per_row; v_idx += kTwoShotThreads) {
                float sum[8];
                const uint64_t off = static_cast<uint64_t>(lr) * vec8_per_row + v_idx;
                ti8_decode_sum_vec8(s_args, off, plane, sum);
                tp_store_pair(s_args.intra_s3_recv, off, plane, sum);
                tp_store_pair(s_args.my_s1_recv, off, plane, sum);
            }
        }
    }
    shelf::runtime::gpu_mcu::verified::sync::p2p_send_release_barrier_sys();
    if (tid == 0u) {
        shelf::runtime::gpu_mcu::verified::sync::p2p_publish_epoch32_sys(
            s_args.intra_flags + ti8_flag_offset(s_args.parity, 2u, b), s_args.seq);
    }

    const uint64_t vec8_per_row = s_args.hidden >> 3u;
    const uint32_t my_rows = (s_args.rows >> 1u) + (s_args.half_owner ? (s_args.rows & 1u) : 0u);
    ti8_apply_epilogue_rows<kMode>(
        s_args, s_args.my_s1_recv, s_bounds[0], s_bounds[2], s_bounds[3],
        wave_sums, s_inv, s_rescale, s_scale, my_rows * vec8_per_row);

    if (!ti8_wait_flag(s_args.my_flags + ti8_flag_offset(s_args.parity, 2u, b), s_args.seq,
                       s_args.aborted, s_aborted)) {
        return;
    }

    ti8_apply_epilogue_rows<kMode>(
        s_args, s_args.my_s3_recv, s_bounds[1], s_bounds[4], s_bounds[5],
        wave_sums, s_inv, s_rescale, s_scale, (s_args.rows - my_rows) * vec8_per_row);

    __syncthreads();
    if (tid == 0u && s_args.my_done_counter != nullptr && s_args.done_slot != nullptr) {
        uint32_t* cnt = s_args.my_done_counter + static_cast<uint64_t>(s_args.parity) * 16u;
        const uint32_t prev =
            shelf::runtime::gpu_mcu::verified::sync::fetch_add_u32_acqrel_device(cnt, 1u);
        if (prev + 1u == tiles) {
            shelf::runtime::gpu_mcu::verified::sync::publish_u32_relaxed_device(cnt, 0u);
            shelf::runtime::gpu_mcu::verified::sync::fence_release_system();
            shelf::runtime::gpu_mcu::verified::sync::p2p_publish_epoch32_sys(
                s_args.done_slot + s_args.self_rank, s_args.done_epoch);
        }
    }
}

template <Tp4OneShotMode kMode, bool kPeerWritten, bool kHasMoe>
__global__ __launch_bounds__(kTwoShotThreads) void tp2_intra_ar_bf16_kernel(
    Tp2IntraArArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t b = blockIdx.x;
    const uint32_t tiles = gridDim.x;

    __shared__ uint32_t s_aborted;
    __shared__ float wave_sums[8];
    __shared__ float s_inv;
    __shared__ uint32_t s_rescale;
    __shared__ float s_scale;
    __shared__ int32_t s_row[16];
    __shared__ float s_weight[16];
    __shared__ float s_gate;
    if (tid == 0u) s_aborted = 0u;
    __syncthreads();

    const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(args.rows) * b) / tiles);
    const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(args.rows) * (b + 1u)) / tiles);
    const uint32_t vec8_per_row = args.hidden >> 3u;
    const uint16_t* own_base = static_cast<const uint16_t*>(args.own);
    if constexpr (!kPeerWritten) {
        uint4* peer_dst = static_cast<uint4*>(args.peer_recv);
        if constexpr (kHasMoe) {
            uint16_t* own_mut = static_cast<uint16_t*>(args.plain_out);
            for (uint32_t row = r0; row < r1; ++row) {
                if (row != r0) __syncthreads();
                ti8_prepare_moe_row(args, row, tid, s_row, s_weight, s_gate);
                const float gate = s_gate;
                uint4* dst = peer_dst + static_cast<uint64_t>(row) * vec8_per_row;
                uint4* own_dst = reinterpret_cast<uint4*>(
                    own_mut + static_cast<uint64_t>(row) * args.own_stride);
                for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                    const uint4 v8 = ti8_compute_moe_vec8(args, row, v << 3u, s_row, s_weight, gate);
                    dst[v] = v8;
                    own_dst[v] = v8;
                }
            }
        } else {
            for (uint32_t row = r0; row < r1; ++row) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    own_base + static_cast<uint64_t>(row) * args.own_stride);
                uint4* dst = peer_dst + static_cast<uint64_t>(row) * vec8_per_row;
                for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                    dst[v] = src[v];
                }
            }
        }
    }
    shelf::runtime::gpu_mcu::verified::sync::p2p_send_release_barrier_sys();
    if (tid == 0u) {
        shelf::runtime::gpu_mcu::verified::sync::p2p_publish_epoch32_sys(
            args.peer_flags + ti8_flag_offset(args.parity, 0u, b), args.seq);
    }
    if (!ti8_wait_flag(args.my_flags + ti8_flag_offset(args.parity, 0u, b), args.seq,
                       args.aborted, s_aborted)) {
        return;
    }

    ti8_apply_epilogue_rows<kMode>(
        args, args.my_recv, 0u, r0, r1, wave_sums, s_inv, s_rescale, s_scale);

    __syncthreads();
    if (tid == 0u && args.my_done_counter != nullptr && args.done_slot != nullptr) {
        uint32_t* cnt = args.my_done_counter + static_cast<uint64_t>(args.parity) * 16u;
        const uint32_t prev =
            shelf::runtime::gpu_mcu::verified::sync::fetch_add_u32_acqrel_device(cnt, 1u);
        if (prev + 1u == tiles) {
            shelf::runtime::gpu_mcu::verified::sync::publish_u32_relaxed_device(cnt, 0u);
            shelf::runtime::gpu_mcu::verified::sync::fence_release_system();
            shelf::runtime::gpu_mcu::verified::sync::p2p_publish_epoch32_sys(
                args.done_slot + args.self_rank, args.done_epoch);
        }
    }
}

__device__ __forceinline__ void tp2_store_nt_u4(uint4* dst, uint4 v) {
    shelf::runtime::gpu_mcu::verified::sync::p2p_store_b128_nt(dst, v.x, v.y, v.z, v.w);
}

template <Tp4OneShotMode kMode, bool kHasMoe>
__global__ __launch_bounds__(kTwoShotThreads) void tp2_intra_rs_bf16_kernel(
    Tp2IntraArArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t b = blockIdx.x;
    const uint32_t tiles = gridDim.x;

    __shared__ uint32_t s_aborted;
    __shared__ float wave_sums[8];
    __shared__ float s_inv;
    __shared__ uint32_t s_rescale;
    __shared__ float s_scale;
    __shared__ int32_t s_row[16];
    __shared__ float s_weight[16];
    __shared__ float s_gate;
    if (tid == 0u) s_aborted = 0u;
    __syncthreads();

    const uint32_t split = args.rs_split_row;
    const uint32_t my_base = args.self_rank == 0u ? 0u : split;
    const uint32_t my_rows = args.self_rank == 0u ? split : (args.rows - split);
    const uint32_t peer_base = args.self_rank == 0u ? split : 0u;
    const uint32_t peer_rows = args.self_rank == 0u ? (args.rows - split) : split;
    const uint32_t pr0 = static_cast<uint32_t>((static_cast<uint64_t>(peer_rows) * b) / tiles);
    const uint32_t pr1 = static_cast<uint32_t>((static_cast<uint64_t>(peer_rows) * (b + 1u)) / tiles);
    const uint32_t mr0 = static_cast<uint32_t>((static_cast<uint64_t>(my_rows) * b) / tiles);
    const uint32_t mr1 = static_cast<uint32_t>((static_cast<uint64_t>(my_rows) * (b + 1u)) / tiles);
    const uint32_t vec8_per_row = args.hidden >> 3u;
    uint4* peer_dst = static_cast<uint4*>(args.peer_recv);

    if constexpr (kHasMoe) {
        for (uint32_t lr = pr0; lr < pr1; ++lr) {
            if (lr != pr0) __syncthreads();
            const uint32_t row = peer_base + lr;
            ti8_prepare_moe_row(args, row, tid, s_row, s_weight, s_gate);
            const float gate = s_gate;
            uint4* dst = peer_dst + static_cast<uint64_t>(lr) * vec8_per_row;
            for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                tp2_store_nt_u4(dst + v, ti8_compute_moe_vec8(args, row, v << 3u, s_row, s_weight, gate));
            }
        }
    } else {
        const uint16_t* own_base = static_cast<const uint16_t*>(args.own);
        for (uint32_t lr = pr0; lr < pr1; ++lr) {
            const uint32_t row = peer_base + lr;
            const uint4* src = reinterpret_cast<const uint4*>(
                own_base + static_cast<uint64_t>(row) * args.own_stride);
            uint4* dst = peer_dst + static_cast<uint64_t>(lr) * vec8_per_row;
            for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                tp2_store_nt_u4(dst + v, src[v]);
            }
        }
    }
    shelf::runtime::gpu_mcu::verified::sync::p2p_send_release_barrier_sys();
    if (tid == 0u) {
        shelf::runtime::gpu_mcu::verified::sync::p2p_publish_epoch32_sys(
            args.peer_flags + ti8_flag_offset(args.parity, 0u, b), args.seq);
    }

    if constexpr (kHasMoe) {
        uint16_t* own_mut = static_cast<uint16_t*>(args.plain_out);
        for (uint32_t lr = mr0; lr < mr1; ++lr) {
            __syncthreads();
            const uint32_t row = my_base + lr;
            ti8_prepare_moe_row(args, row, tid, s_row, s_weight, s_gate);
            const float gate = s_gate;
            uint4* own_dst = reinterpret_cast<uint4*>(
                own_mut + static_cast<uint64_t>(row) * args.own_stride);
            for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
                own_dst[v] = ti8_compute_moe_vec8(args, row, v << 3u, s_row, s_weight, gate);
            }
        }
        __syncthreads();
    }

    if (!ti8_wait_flag(args.my_flags + ti8_flag_offset(args.parity, 0u, b), args.seq,
                       args.aborted, s_aborted)) {
        return;
    }
    shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();

    ti8_apply_epilogue_rows<kMode>(
        args, args.my_recv, my_base, mr0, mr1, wave_sums, s_inv, s_rescale, s_scale);

    __syncthreads();
    if (tid == 0u && args.my_done_counter != nullptr && args.done_slot != nullptr) {
        uint32_t* cnt = args.my_done_counter + static_cast<uint64_t>(args.parity) * 16u;
        const uint32_t prev =
            shelf::runtime::gpu_mcu::verified::sync::fetch_add_u32_acqrel_device(cnt, 1u);
        if (prev + 1u == tiles) {
            shelf::runtime::gpu_mcu::verified::sync::publish_u32_relaxed_device(cnt, 0u);
            shelf::runtime::gpu_mcu::verified::sync::fence_release_system();
            shelf::runtime::gpu_mcu::verified::sync::p2p_publish_epoch32_sys(
                args.done_slot + args.self_rank, args.done_epoch);
        }
    }
}

__global__ __launch_bounds__(kTwoShotThreads) void tp2_sp_allgather_bf16_kernel(
    Tp2AllGatherArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t b = blockIdx.x;
    const uint32_t tiles = gridDim.x;

    __shared__ uint32_t s_aborted;
    if (tid == 0u) s_aborted = 0u;
    __syncthreads();

    if (tid == 0u) {
        shelf::runtime::gpu_mcu::verified::sync::p2p_publish_epoch32_sys(
            args.peer_flags + ti8_flag_offset(args.parity, 1u, b), args.seq);
    }
    if (!ti8_wait_flag(args.my_flags + ti8_flag_offset(args.parity, 1u, b), args.seq,
                       args.aborted, s_aborted)) {
        return;
    }

    shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();
    const uint32_t my_base = args.self_rank == 0u ? 0u : args.split_row;
    const uint32_t my_rows = args.self_rank == 0u ? args.split_row : (args.rows - args.split_row);
    const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(my_rows) * b) / tiles);
    const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(my_rows) * (b + 1u)) / tiles);
    const uint32_t vec8_per_row = args.features >> 3u;
    const uint16_t* src_base = static_cast<const uint16_t*>(args.my_buf);
    uint16_t* dst_base = static_cast<uint16_t*>(args.peer_buf);
    for (uint32_t lr = r0; lr < r1; ++lr) {
        const uint64_t row_off = static_cast<uint64_t>(my_base + lr) * args.row_stride;
        const uint4* src = reinterpret_cast<const uint4*>(src_base + row_off);
        uint4* dst = reinterpret_cast<uint4*>(dst_base + row_off);
        for (uint32_t v = tid; v < vec8_per_row; v += kTwoShotThreads) {
            tp2_store_nt_u4(dst + v, src[v]);
        }
    }
    shelf::runtime::gpu_mcu::verified::sync::p2p_send_release_barrier_sys();
    if (tid == 0u) {
        shelf::runtime::gpu_mcu::verified::sync::p2p_publish_epoch32_sys(
            args.peer_flags + ti8_flag_offset(args.parity, 2u, b), args.seq);
    }
    if (!ti8_wait_flag(args.my_flags + ti8_flag_offset(args.parity, 2u, b), args.seq,
                       args.aborted, s_aborted)) {
        return;
    }
    shelf::runtime::gpu_mcu::verified::sync::fence_acquire_system();
}

__global__ __launch_bounds__(kTwoShotThreads) void tp_ti8_roundtrip_bf16_kernel(
    const uint4* __restrict__ src, uint8_t* __restrict__ wire, uint4* __restrict__ dst,
    uint64_t total_vec8) {
    const uint64_t c2_off = total_vec8 * 8ull;
    auto* c01_buf = reinterpret_cast<uint2*>(wire);
    auto* c2_buf = reinterpret_cast<uint32_t*>(wire + c2_off);

    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t v_idx = start; v_idx < total_vec8; v_idx += stride) {
        float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        add_u4_bf16x8(src[v_idx], v);
        uint2 c01{};
        uint32_t c2 = 0u;
        ti8_encode_vec8_q10(v, c01, c2);
        c01_buf[v_idx] = c01;
        c2_buf[v_idx] = c2;
        float out_v[8];
        ti8_decode_vec8_q10(c01, c2, out_v);
        dst[v_idx] = pack_u4_bf16x8(out_v);
    }
}

}  // namespace

hipError_t launch_tp4_twoshot_ti8_ar_bf16(const Tp4TwoShotTi8Args& args, hipStream_t stream) {
    if (args.self_rank >= 4u || args.intra_rank >= 4u || args.cross_rank >= 4u ||
        args.self_rank == args.intra_rank || args.self_rank == args.cross_rank ||
        args.intra_rank == args.cross_rank || args.is_sw0 > 1u ||
        args.half_owner > 1u || args.parity > 1u || args.rows < 2u ||
        args.hidden == 0u || (args.hidden & 31u) != 0u || args.seq == 0u) {
        return hipErrorInvalidValue;
    }
    if (args.aborted == nullptr || args.my_s1_recv == nullptr || args.intra_s1_recv == nullptr ||
        args.my_s2_recv == nullptr || args.cross_s2_recv == nullptr ||
        args.my_s2_self == nullptr || args.my_s3_recv == nullptr ||
        args.intra_s3_recv == nullptr || args.my_flags == nullptr ||
        args.intra_flags == nullptr || args.cross_flags == nullptr) {
        return hipErrorInvalidValue;
    }
    if (((reinterpret_cast<uintptr_t>(args.my_s1_recv) |
          reinterpret_cast<uintptr_t>(args.intra_s1_recv) |
          reinterpret_cast<uintptr_t>(args.my_s2_recv) |
          reinterpret_cast<uintptr_t>(args.cross_s2_recv) |
          reinterpret_cast<uintptr_t>(args.my_s2_self) |
          reinterpret_cast<uintptr_t>(args.my_s3_recv) |
          reinterpret_cast<uintptr_t>(args.intra_s3_recv)) & 15u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (args.has_moe_combine) {
        if ((args.moe_include_experts && !args.moe_expert_rows) ||
            args.moe_top_k == 0u || args.moe_top_k > 16u) {
            return hipErrorInvalidValue;
        }
        if (args.moe_include_experts) {
            if (args.moe_expert_output == nullptr || args.moe_sel_weight == nullptr ||
                args.moe_slot_row_of == nullptr ||
                args.moe_expert_row_stride < args.hidden || (args.moe_expert_row_stride & 7u) != 0u ||
                (reinterpret_cast<uintptr_t>(args.moe_expert_output) & 15u) != 0u) {
                return hipErrorInvalidValue;
            }
        }
        if (args.moe_shared_output != nullptr) {
            if (args.moe_shared_gate_weight == nullptr ||
                args.moe_shared_row_stride < args.hidden || (args.moe_shared_row_stride & 7u) != 0u ||
                args.moe_shared_gate_row_stride == 0u ||
                (reinterpret_cast<uintptr_t>(args.moe_shared_output) & 15u) != 0u) {
                return hipErrorInvalidValue;
            }
        }
        if (args.mode == Tp4OneShotMode::Plain &&
            (args.own_stride < args.hidden || (args.own_stride & 7u) != 0u)) {
            return hipErrorInvalidValue;
        }
    } else {
        if (args.own == nullptr || args.own_stride < args.hidden || (args.own_stride & 7u) != 0u ||
            (reinterpret_cast<uintptr_t>(args.own) & 15u) != 0u) {
            return hipErrorInvalidValue;
        }
    }
    if (args.mode == Tp4OneShotMode::Plain) {
        if (args.plain_out == nullptr || (reinterpret_cast<uintptr_t>(args.plain_out) & 15u) != 0u) {
            return hipErrorInvalidValue;
        }
    } else if (args.mode == Tp4OneShotMode::ResidualAdd) {
        if (args.raw == nullptr || args.out == nullptr ||
            args.raw_stride < args.hidden || args.output_stride < args.hidden ||
            (args.raw_stride & 7u) != 0u || (args.output_stride & 7u) != 0u ||
            ((reinterpret_cast<uintptr_t>(args.raw) | reinterpret_cast<uintptr_t>(args.out)) & 15u) != 0u) {
            return hipErrorInvalidValue;
        }
    } else {
        const uint64_t width = static_cast<uint64_t>(args.hidden) * args.hc;
        if (args.hc == 0u || args.raw == nullptr || args.injection == nullptr || args.out == nullptr ||
            args.raw_stride < width || args.output_stride < width || args.injection_stride < args.hc ||
            (args.raw_stride & 7u) != 0u || (args.output_stride & 7u) != 0u ||
            ((reinterpret_cast<uintptr_t>(args.raw) | reinterpret_cast<uintptr_t>(args.out)) & 15u) != 0u) {
            return hipErrorInvalidValue;
        }
        if (args.mode == Tp4OneShotMode::HyperApplyRmsNorm) {
            if (args.norm_weight == nullptr || args.norm_out == nullptr ||
                args.norm_output_stride < width || (args.norm_output_stride & 7u) != 0u ||
                ((reinterpret_cast<uintptr_t>(args.norm_weight) |
                  reinterpret_cast<uintptr_t>(args.norm_out)) & 15u) != 0u) {
                return hipErrorInvalidValue;
            }
        }
    }
    const uint32_t min_half_rows = args.rows >> 1u;
    const uint32_t grid = min_half_rows < kTp4TwoShotMaxTiles ? min_half_rows : kTp4TwoShotMaxTiles;
    auto launch_mode = [&]<bool kHasMoe>() -> hipError_t {
        switch (args.mode) {
            case Tp4OneShotMode::Plain:
                tp4_twoshot_ti8_ar_bf16_kernel<Tp4OneShotMode::Plain, kHasMoe>
                    <<<grid, kTwoShotThreads, 0, stream>>>(args);
                return hipGetLastError();
            case Tp4OneShotMode::ResidualAdd:
                tp4_twoshot_ti8_ar_bf16_kernel<Tp4OneShotMode::ResidualAdd, kHasMoe>
                    <<<grid, kTwoShotThreads, 0, stream>>>(args);
                return hipGetLastError();
            case Tp4OneShotMode::HyperApply:
                tp4_twoshot_ti8_ar_bf16_kernel<Tp4OneShotMode::HyperApply, kHasMoe>
                    <<<grid, kTwoShotThreads, 0, stream>>>(args);
                return hipGetLastError();
            case Tp4OneShotMode::HyperApplyRmsNorm:
                tp4_twoshot_ti8_ar_bf16_kernel<Tp4OneShotMode::HyperApplyRmsNorm, kHasMoe>
                    <<<grid, kTwoShotThreads, 0, stream>>>(args);
                return hipGetLastError();
        }
        return hipErrorInvalidValue;
    };
    return args.has_moe_combine ? launch_mode.template operator()<true>()
                                : launch_mode.template operator()<false>();
}

hipError_t launch_tp2_intra_ar_bf16(const Tp2IntraArArgs& args, hipStream_t stream) {
    if ((args.peer_written && args.own_stride != args.hidden) ||
        args.self_rank >= 2u || args.parity > 1u || args.rows == 0u ||
        args.hidden == 0u || (args.hidden & 7u) != 0u ||
        args.own_stride < args.hidden || (args.own_stride & 7u) != 0u || args.seq == 0u) {
        return hipErrorInvalidValue;
    }
    if (args.aborted == nullptr || args.my_recv == nullptr || args.peer_recv == nullptr ||
        args.my_flags == nullptr || args.peer_flags == nullptr || args.own == nullptr) {
        return hipErrorInvalidValue;
    }
    if (((reinterpret_cast<uintptr_t>(args.own) |
          reinterpret_cast<uintptr_t>(args.my_recv) |
          reinterpret_cast<uintptr_t>(args.peer_recv)) & 15u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (args.mode == Tp4OneShotMode::Plain) {
        if (args.plain_out == nullptr || (reinterpret_cast<uintptr_t>(args.plain_out) & 15u) != 0u) {
            return hipErrorInvalidValue;
        }
    } else if (args.mode == Tp4OneShotMode::ResidualAdd) {
        if (args.raw == nullptr || args.out == nullptr ||
            args.raw_stride < args.hidden || args.output_stride < args.hidden ||
            (args.raw_stride & 7u) != 0u || (args.output_stride & 7u) != 0u ||
            ((reinterpret_cast<uintptr_t>(args.raw) | reinterpret_cast<uintptr_t>(args.out)) & 15u) != 0u) {
            return hipErrorInvalidValue;
        }
    } else {
        const uint64_t width = static_cast<uint64_t>(args.hidden) * args.hc;
        if (args.hc == 0u || args.raw == nullptr || args.injection == nullptr || args.out == nullptr ||
            (reinterpret_cast<uintptr_t>(args.injection) & 1u) != 0u ||
            args.raw_stride < width || args.output_stride < width || args.injection_stride < args.hc ||
            (args.raw_stride & 7u) != 0u || (args.output_stride & 7u) != 0u ||
            ((reinterpret_cast<uintptr_t>(args.raw) | reinterpret_cast<uintptr_t>(args.out)) & 15u) != 0u) {
            return hipErrorInvalidValue;
        }
        if (args.mode == Tp4OneShotMode::HyperApplyRmsNorm) {
            if (args.norm_weight == nullptr || args.norm_out == nullptr ||
                args.norm_output_stride < width || (args.norm_output_stride & 7u) != 0u ||
                ((reinterpret_cast<uintptr_t>(args.norm_weight) |
                  reinterpret_cast<uintptr_t>(args.norm_out)) & 15u) != 0u) {
                return hipErrorInvalidValue;
            }
        }
    }
    if (args.has_moe_combine) {
        if (args.peer_written || args.plain_out != args.own ||
            (reinterpret_cast<uintptr_t>(args.plain_out) & 15u) != 0u ||
            (!args.moe_include_experts && args.moe_shared_output == nullptr)) {
            return hipErrorInvalidValue;
        }
        if (args.moe_include_experts) {
            if (!args.moe_expert_rows || args.moe_top_k == 0u || args.moe_top_k > 16u ||
                args.moe_expert_output == nullptr || args.moe_sel_weight == nullptr ||
                args.moe_slot_row_of == nullptr || args.moe_expert_row_stride < args.hidden ||
                (args.moe_expert_row_stride & 7u) != 0u ||
                (reinterpret_cast<uintptr_t>(args.moe_expert_output) & 15u) != 0u) {
                return hipErrorInvalidValue;
            }
        }
        if (args.moe_shared_output != nullptr) {
            if (args.moe_shared_gate_weight == nullptr ||
                args.moe_shared_row_stride < args.hidden ||
                (args.moe_shared_row_stride & 7u) != 0u ||
                args.moe_shared_gate_row_stride == 0u ||
                (reinterpret_cast<uintptr_t>(args.moe_shared_output) & 15u) != 0u) {
                return hipErrorInvalidValue;
            }
        }
    }
    if (args.rs_split_row != 0u) {
        if (args.peer_written || args.rs_split_row >= args.rows) {
            return hipErrorInvalidValue;
        }
        const uint32_t other_half = args.rows - args.rs_split_row;
        const uint32_t min_half = args.rs_split_row < other_half ? args.rs_split_row : other_half;
        const uint32_t rs_grid = min_half < kTp4TwoShotMaxTiles ? min_half : kTp4TwoShotMaxTiles;
        auto launch_rs = [&]<bool kHasMoe>() -> hipError_t {
            switch (args.mode) {
                case Tp4OneShotMode::Plain:
                    tp2_intra_rs_bf16_kernel<Tp4OneShotMode::Plain, kHasMoe>
                        <<<rs_grid, kTwoShotThreads, 0, stream>>>(args);
                    return hipGetLastError();
                case Tp4OneShotMode::ResidualAdd:
                    tp2_intra_rs_bf16_kernel<Tp4OneShotMode::ResidualAdd, kHasMoe>
                        <<<rs_grid, kTwoShotThreads, 0, stream>>>(args);
                    return hipGetLastError();
                case Tp4OneShotMode::HyperApply:
                    tp2_intra_rs_bf16_kernel<Tp4OneShotMode::HyperApply, kHasMoe>
                        <<<rs_grid, kTwoShotThreads, 0, stream>>>(args);
                    return hipGetLastError();
                case Tp4OneShotMode::HyperApplyRmsNorm:
                    tp2_intra_rs_bf16_kernel<Tp4OneShotMode::HyperApplyRmsNorm, kHasMoe>
                        <<<rs_grid, kTwoShotThreads, 0, stream>>>(args);
                    return hipGetLastError();
            }
            return hipErrorInvalidValue;
        };
        return args.has_moe_combine ? launch_rs.template operator()<true>()
                                    : launch_rs.template operator()<false>();
    }
    const uint32_t grid = args.rows < kTp4TwoShotMaxTiles ? args.rows : kTp4TwoShotMaxTiles;
    auto launch_tp2 = [&]<bool kPeerWritten, bool kHasMoe>() -> hipError_t {
        switch (args.mode) {
            case Tp4OneShotMode::Plain:
                tp2_intra_ar_bf16_kernel<Tp4OneShotMode::Plain, kPeerWritten, kHasMoe>
                    <<<grid, kTwoShotThreads, 0, stream>>>(args);
                return hipGetLastError();
            case Tp4OneShotMode::ResidualAdd:
                tp2_intra_ar_bf16_kernel<Tp4OneShotMode::ResidualAdd, kPeerWritten, kHasMoe>
                    <<<grid, kTwoShotThreads, 0, stream>>>(args);
                return hipGetLastError();
            case Tp4OneShotMode::HyperApply:
                tp2_intra_ar_bf16_kernel<Tp4OneShotMode::HyperApply, kPeerWritten, kHasMoe>
                    <<<grid, kTwoShotThreads, 0, stream>>>(args);
                return hipGetLastError();
            case Tp4OneShotMode::HyperApplyRmsNorm:
                tp2_intra_ar_bf16_kernel<Tp4OneShotMode::HyperApplyRmsNorm, kPeerWritten, kHasMoe>
                    <<<grid, kTwoShotThreads, 0, stream>>>(args);
                return hipGetLastError();
        }
        return hipErrorInvalidValue;
    };
    if (args.has_moe_combine) return launch_tp2.template operator()<false, true>();
    return args.peer_written ? launch_tp2.template operator()<true, false>()
                             : launch_tp2.template operator()<false, false>();
}

hipError_t launch_tp2_sp_allgather_bf16(const Tp2AllGatherArgs& args, hipStream_t stream) {
    if (args.aborted == nullptr || args.self_rank >= 2u || args.parity > 1u || args.rows < 2u ||
        args.split_row == 0u || args.split_row >= args.rows ||
        args.features == 0u || (args.features & 7u) != 0u ||
        args.row_stride < args.features || (args.row_stride & 7u) != 0u ||
        args.seq == 0u || args.my_buf == nullptr || args.peer_buf == nullptr ||
        args.my_flags == nullptr || args.peer_flags == nullptr) {
        return hipErrorInvalidValue;
    }
    if (((reinterpret_cast<uintptr_t>(args.my_buf) |
          reinterpret_cast<uintptr_t>(args.peer_buf)) & 15u) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint32_t other_half = args.rows - args.split_row;
    const uint32_t min_half = args.split_row < other_half ? args.split_row : other_half;
    const uint32_t grid = min_half < 32u ? min_half : 32u;
    tp2_sp_allgather_bf16_kernel<<<grid, kTwoShotThreads, 0, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_tp_ti8_roundtrip_bf16(const void* src, void* wire, void* dst,
                                        uint64_t num_elements, hipStream_t stream) {
    if (num_elements == 0u) return hipSuccess;
    if (src == nullptr || wire == nullptr || dst == nullptr || (num_elements & 31u) != 0u ||
        ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(wire) |
          reinterpret_cast<uintptr_t>(dst)) & 15u) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint64_t total_vec8 = num_elements >> 3u;
    const uint64_t blocks = (total_vec8 + kTwoShotThreads - 1u) / kTwoShotThreads;
    const uint32_t grid = static_cast<uint32_t>(blocks > 1024u ? 1024u : blocks);
    tp_ti8_roundtrip_bf16_kernel<<<grid, kTwoShotThreads, 0, stream>>>(
        static_cast<const uint4*>(src), static_cast<uint8_t*>(wire),
        static_cast<uint4*>(dst), total_vec8);
    return hipGetLastError();
}

}  // namespace shelf::kernel
