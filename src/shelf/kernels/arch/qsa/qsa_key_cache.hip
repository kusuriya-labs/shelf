#include <shelf/kernels/arch/qsa/qsa_key_cache.h>
#include <shelf/kernels/arch/qsa/detail/qsa_common.h>
#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/kernels/optimized/detail/rmsnorm_device.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/kernels/fused/detail/rotg4_encode.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/workers/moe_exl3_abi.h>
#include <hip/hip_fp8.h>
#endif

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace shelf::kernel {
namespace {
using namespace detail::qsa;

constexpr uint32_t kThreads = kQsaThreads;

__global__ __launch_bounds__(kQsaHeadDim) void qsa_coarse_rebuild_kernel(
    QsaCoarseRebuildArgs args) {
    const uint32_t cg = blockIdx.x;
    const uint32_t state_idx = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (cg >= args.coarse_blocks || cg >= args.max_coarse_blocks ||
        state_idx >= args.num_qsa_states) {
        return;
    }
    const uint64_t pooled_elem_off =
        static_cast<uint64_t>(args.slot) * args.pooled_slot_stride +
        static_cast<uint64_t>(state_idx) * args.pooled_layer_stride;
    const bf16_t* pooled = args.index_dtype == kQsaIndexBf16
        ? (args.pooled_base + pooled_elem_off)
        : reinterpret_cast<const bf16_t*>(
              reinterpret_cast<const uint8_t*>(args.pooled_base) + pooled_elem_off);
    const uint16_t* scales = args.pooled_scales_base != nullptr
        ? (args.pooled_scales_base +
           static_cast<uint64_t>(args.slot) * args.pooled_scale_slot_stride +
           static_cast<uint64_t>(state_idx) * args.pooled_scale_layer_stride)
        : nullptr;
    bf16_t* coarse = args.coarse_base +
        static_cast<uint64_t>(args.slot) * args.coarse_slot_stride +
        static_cast<uint64_t>(state_idx) * args.coarse_layer_stride;
    const uint32_t b0 = cg << 4u;
    if (b0 + 16u > args.max_blocks) return;
    float kmax = qsa_load_pooled_elem(pooled, scales, b0, args.head_dim, args.index_dtype, d);
    float kmin = kmax;
#pragma unroll
    for (uint32_t bi = 1u; bi < 16u; ++bi) {
        const float kv =
            qsa_load_pooled_elem(pooled, scales, b0 + bi, args.head_dim, args.index_dtype, d);
        kmax = fmaxf(kmax, kv);
        kmin = fminf(kmin, kv);
    }
    bf16_t* cdst = coarse + static_cast<uint64_t>(cg) * 2u * args.head_dim;
    cdst[d] = bf16_from(kmax);
    cdst[args.head_dim + d] = bf16_from(kmin);
}

__device__ __forceinline__ float qsa_rope_value(
    const float* normed, uint32_t d, uint32_t rotary_dim,
    float start, float position_scale, const double* inv_freq, float theta) {
    const uint32_t half = rotary_dim / 2u;
    if (d < half) {
        const float exponent = -2.0f * static_cast<float>(d) /
                               static_cast<float>(rotary_dim);
        const float frequency = inv_freq != nullptr
                                    ? static_cast<float>(inv_freq[d])
                                    : powf(theta, exponent);
        const float angle = (start / position_scale) * frequency;
        const float cosine = cosf(angle);
        const float sine = sinf(angle);
        return normed[d] * cosine - normed[d + half] * sine;
    }
    if (d < rotary_dim) {
        const uint32_t i = d - half;
        const float exponent = -2.0f * static_cast<float>(i) /
                               static_cast<float>(rotary_dim);
        const float frequency = inv_freq != nullptr
                                    ? static_cast<float>(inv_freq[i])
                                    : powf(theta, exponent);
        const float angle = (start / position_scale) * frequency;
        const float cosine = cosf(angle);
        const float sine = sinf(angle);
        return normed[d] * cosine + normed[i] * sine;
    }
    return normed[d];
}

__device__ __forceinline__ void qsa_store_pooled_block(
    bf16_t* pooled_layer, uint16_t* scales_layer,
    uint32_t block_idx, uint32_t head_dim, uint32_t index_dtype,
    float val, float* scratch, uint32_t d) {
    if (index_dtype == kQsaIndexBf16) {
        pooled_layer[static_cast<std::uint64_t>(block_idx) * head_dim + d] = bf16_from(val);
        return;
    }
    uint8_t* dst = reinterpret_cast<uint8_t*>(pooled_layer) +
                   static_cast<std::uint64_t>(block_idx) * head_dim;
    val = isfinite(val) ? val : 0.0f;
    const float max_abs = block_max(scratch, fabsf(val));
    uint16_t scale_bits = 0u;
    float inv_scale = 1.0f;
    qsa_make_fp16_scale(max_abs, scale_bits, inv_scale);
    dst[d] = qsa_encode_int8(val * inv_scale);
    if (d == 0u) {
        scales_layer[block_idx] = scale_bits;
    }
}

__device__ __forceinline__ void qsa_update_keys(QsaKeyCacheBatchArgs args) {
    const uint32_t d = threadIdx.x;
    __shared__ float scratch[kQsaHeadDim];
    __shared__ float normed[kQsaHeadDim];
    uint32_t slot = args.replay_slot;
    uint32_t row_begin = 0u;
    uint32_t row_count = args.replay_rows;
    if (args.requests != nullptr) {
        const ::shelf::runtime::DeviceRequestDescriptor request = args.requests[blockIdx.x];
        slot = request.request_handle.slot;
        row_begin = request.row_begin;
        row_count = request.row_count;
    }
    if (slot >= args.max_sequences) return;
    const std::uint64_t pooled_elem_off =
        static_cast<std::uint64_t>(slot) * args.pooled_slot_stride +
        static_cast<std::uint64_t>(args.state_index) * args.pooled_layer_stride;
    bf16_t* pooled = args.index_dtype == kQsaIndexBf16
                         ? (args.pooled_base + pooled_elem_off)
                         : reinterpret_cast<bf16_t*>(
                               reinterpret_cast<uint8_t*>(args.pooled_base) + pooled_elem_off);
    uint16_t* pooled_scales =
        args.pooled_scales_base != nullptr
            ? (args.pooled_scales_base +
               static_cast<std::uint64_t>(slot) * args.pooled_scale_slot_stride +
               static_cast<std::uint64_t>(args.state_index) * args.pooled_scale_layer_stride)
            : nullptr;
    bf16_t* partial = args.partial_base +
                      static_cast<std::uint64_t>(slot) * args.partial_slot_stride +
                      static_cast<std::uint64_t>(args.state_index) *
                          args.partial_layer_stride;
    uint32_t* pool_count_ptr =
        args.pool_count_base +
        static_cast<std::uint64_t>(slot) * args.count_slot_stride +
        static_cast<std::uint64_t>(args.state_index) * args.count_layer_stride;
    uint32_t* partial_count_ptr =
        args.partial_count_base +
        static_cast<std::uint64_t>(slot) * args.count_slot_stride +
        static_cast<std::uint64_t>(args.state_index) * args.count_layer_stride;

    uint32_t partial_count = *partial_count_ptr;
    uint32_t pool_count = *pool_count_ptr;
    for (uint32_t t = 0; t < row_count; ++t) {
        const uint32_t row = row_begin + t;
        if (row >= args.actual_rows) break;
        if (args.partial_history != nullptr && row < args.history_rows) {
            bf16_t* hp = args.partial_history +
                static_cast<std::uint64_t>(args.state_index) *
                    args.history_partial_state_stride +
                static_cast<std::uint64_t>(row) * args.compress_ratio * args.head_dim;
            for (uint32_t i = 0; i < args.compress_ratio; ++i) {
                hp[static_cast<std::uint64_t>(i) * args.head_dim + d] =
                    partial[static_cast<std::uint64_t>(i) * args.head_dim + d];
            }
            if (d == 0u && args.count_history != nullptr) {
                uint32_t* hc = args.count_history +
                    static_cast<std::uint64_t>(args.state_index) *
                        args.history_count_state_stride +
                    static_cast<std::uint64_t>(row) * 2u;
                hc[0] = pool_count;
                hc[1] = partial_count;
            }
        }
        const uint32_t src_row = args.raw_row_map != nullptr
                                     ? static_cast<uint32_t>(args.raw_row_map[row])
                                     : row;
        const bf16_t* raw =
            args.raw_keys + static_cast<std::uint64_t>(src_row) * args.raw_row_stride;
        if (args.key_journal != nullptr && row < args.journal_rows) {
            args.key_journal[static_cast<std::uint64_t>(row) * args.head_dim + d] = raw[d];
        }
        partial[static_cast<std::uint64_t>(partial_count) * args.head_dim + d] = raw[d];
        ++partial_count;
        __syncthreads();
        if (partial_count == args.compress_ratio) {
            float mean = 0.0f;
            for (uint32_t i = 0; i < args.compress_ratio; ++i) {
                mean += bf16_value(partial +
                                   static_cast<std::uint64_t>(i) * args.head_dim + d);
            }
            mean /= static_cast<float>(args.compress_ratio);
            const float square = block_sum(scratch, mean * mean);
            __syncthreads();
            const float inv = qsa_pooled_key_inv_rms(square, args.head_dim, args.eps);
            normed[d] = qsa_pooled_key_norm_elem(mean, inv, args.norm_weight, d);
            __syncthreads();
            if (pool_count < args.max_blocks) {
                const uint32_t position = args.positions[row];
                const uint32_t start = position >= args.compress_ratio - 1u
                                           ? position - (args.compress_ratio - 1u)
                                           : 0u;
                const float val = qsa_rope_value(
                    normed, d, args.rotary_dim, static_cast<float>(start),
                    args.position_scale, args.inv_freq, args.theta);
                qsa_store_pooled_block(pooled, pooled_scales, pool_count, args.head_dim,
                                       args.index_dtype, val, scratch, d);
                ++pool_count;
                if (args.coarse_base != nullptr && (pool_count & 15u) == 0u) {
                    const uint32_t cg = (pool_count >> 4u) - 1u;
                    if (cg < args.max_coarse_blocks) {
                        __threadfence_block();
                        __syncthreads();
                        bf16_t* coarse_layer =
                            args.coarse_base +
                            static_cast<std::uint64_t>(slot) * args.coarse_slot_stride +
                            static_cast<std::uint64_t>(args.state_index) *
                                args.coarse_layer_stride;
                        const uint32_t b0 = cg << 4u;
                        float kmax = qsa_load_pooled_elem(
                            pooled, pooled_scales, b0, args.head_dim, args.index_dtype, d);
                        float kmin = kmax;
                        for (uint32_t bi = 1u; bi < 16u; ++bi) {
                            const float kv = qsa_load_pooled_elem(
                                pooled, pooled_scales, b0 + bi, args.head_dim, args.index_dtype, d);
                            kmax = fmaxf(kmax, kv);
                            kmin = fminf(kmin, kv);
                        }
                        bf16_t* cdst =
                            coarse_layer + static_cast<std::uint64_t>(cg) * 2u * args.head_dim;
                        cdst[d] = bf16_from(kmax);
                        cdst[args.head_dim + d] = bf16_from(kmin);
                    }
                }
            }
            partial_count = 0;
            __syncthreads();
        }
    }
    if (d == 0u) {
        *partial_count_ptr = partial_count;
        *pool_count_ptr = pool_count;
    }
}

__global__ __launch_bounds__(kQsaHeadDim) void qsa_key_cache_batch_kernel(
    QsaKeyCacheBatchArgs args) {
    qsa_update_keys(args);
}

__device__ __forceinline__ void qsa_rope_store(
    bf16_t* dst, const float* normed, uint32_t d, uint32_t rotary_dim,
    float start, float position_scale, const double* inv_freq, float theta) {
    const uint32_t half = rotary_dim / 2u;
    if (d < half) {
        const float exponent = -2.0f * static_cast<float>(d) /
                               static_cast<float>(rotary_dim);
        const float frequency = inv_freq != nullptr
                                    ? static_cast<float>(inv_freq[d])
                                    : powf(theta, exponent);
        const float angle = (start / position_scale) * frequency;
        const float cosine = cosf(angle);
        const float sine = sinf(angle);
        const float x0 = normed[d];
        const float x1 = normed[d + half];
        dst[d] = bf16_from(x0 * cosine - x1 * sine);
    } else if (d < rotary_dim) {
        const uint32_t i = d - half;
        const float exponent = -2.0f * static_cast<float>(i) /
                               static_cast<float>(rotary_dim);
        const float frequency = inv_freq != nullptr
                                    ? static_cast<float>(inv_freq[i])
                                    : powf(theta, exponent);
        const float angle = (start / position_scale) * frequency;
        const float cosine = cosf(angle);
        const float sine = sinf(angle);
        const float x0 = normed[i];
        const float x1 = normed[d];
        dst[d] = bf16_from(x1 * cosine + x0 * sine);
    } else {
        dst[d] = bf16_from(normed[d]);
    }
}

__global__ __launch_bounds__(kQsaHeadDim) void qsa_decode_prep_kernel(
    QsaKeyCacheBatchArgs args, QsaDecodePrep prep) {
    const uint32_t head = blockIdx.y;
    if (head == 4u) {
        qsa_update_keys(args);
        return;
    }
    const auto request = args.requests[blockIdx.x];
    const uint32_t row = request.row_begin;
    if (request.row_count != 1u || row >= args.actual_rows) return;
    const uint32_t lane = threadIdx.x;
    const bf16_t* x =
        prep.query + static_cast<std::size_t>(row) * prep.query_stride + head * kQsaHeadDim;
    __shared__ float normed[kQsaHeadDim];
    static_assert(kQsaHeadDim == 32u * 4u);
    if (lane < 32u) {
        const uint32_t base = lane * 4u;
        const float x0 = bf16_value(x + base);
        const float x1 = bf16_value(x + base + 1u);
        const float x2 = bf16_value(x + base + 2u);
        const float x3 = bf16_value(x + base + 3u);
        float sum0 = x0 * x0;
        float sum1 = x1 * x1;
        sum0 = __fmaf_rn(x2, x2, sum0);
        sum1 = __fmaf_rn(x3, x3, sum1);
        const float total = __shfl(detail::rms_wave_reduce_sum(sum0 + sum1), 0, 32);
        float inv = rsqrtf(total / static_cast<float>(kQsaHeadDim) + prep.query_eps);
        if (__builtin_expect(detail::rms_needs_scaling(total, kQsaHeadDim, prep.query_eps), 0)) {
            float m = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            const float max_abs = detail::rms_scale(
                __shfl(detail::rms_wave_reduce_max(m), 0, 32), prep.query_eps);
            if (isfinite(max_abs) && max_abs > 0.0f) {
                const float s0 = x0 / max_abs;
                const float s1 = x1 / max_abs;
                const float s2 = x2 / max_abs;
                const float s3 = x3 / max_abs;
                float ss = __fmaf_rn(s2, s2, s0 * s0) + __fmaf_rn(s3, s3, s1 * s1);
                const float stotal = __shfl(detail::rms_wave_reduce_sum(ss), 0, 32);
                const float seps = (prep.query_eps / max_abs) / max_abs;
                inv = rsqrtf(stotal / static_cast<float>(kQsaHeadDim) + seps) / max_abs;
            }
        }
        const float vals[4] = {x0, x1, x2, x3};
        for (uint32_t j = 0u; j < 4u; ++j) {
            const bf16_t rounded = bf16_from(
                (vals[j] * inv) * (1.0f + bf16_value(prep.query_norm + base + j)));
            normed[base + j] = bf16_value(&rounded);
        }
    }
    __syncthreads();
    bf16_t* dst =
        prep.output + static_cast<std::size_t>(row) * prep.output_stride + head * kQsaHeadDim;
    qsa_rope_store(dst, normed, lane, args.rotary_dim,
                   static_cast<float>(args.positions[row]), args.position_scale,
                   args.inv_freq, args.theta);
}

// Prefill form of the batch key cache: one CTA per completed compressed block.
// Each CTA reads its own rows from raw_keys, so no cross-block ordering is needed.
// The caller uses this only when partial_history is null (no speculative snapshots).
__global__ __launch_bounds__(kThreads) void qsa_key_cache_blocks_kernel(
    QsaKeyCacheBatchArgs args) {
    const uint32_t d = threadIdx.x;
    const ::shelf::runtime::DeviceRequestDescriptor request = args.requests[blockIdx.y];
    const uint32_t slot = request.request_handle.slot;
    if (slot >= args.max_sequences) return;
    const uint32_t row_begin = request.row_begin;
    const uint32_t row_end = row_begin + request.row_count < args.actual_rows
                                 ? row_begin + request.row_count
                                 : args.actual_rows;
    if (row_end <= row_begin) return;
    const uint32_t rows_here = row_end - row_begin;
    const uint32_t cr = args.compress_ratio;
    const uint32_t unit = blockIdx.x;
    if (cr < 2u || unit > (rows_here + cr - 1u) / cr + 1u) return;

    const std::uint64_t pooled_elem_off =
        static_cast<std::uint64_t>(slot) * args.pooled_slot_stride +
        static_cast<std::uint64_t>(args.state_index) * args.pooled_layer_stride;
    bf16_t* pooled = args.index_dtype == kQsaIndexBf16
                         ? (args.pooled_base + pooled_elem_off)
                         : reinterpret_cast<bf16_t*>(
                               reinterpret_cast<uint8_t*>(args.pooled_base) + pooled_elem_off);
    uint16_t* pooled_scales =
        args.pooled_scales_base != nullptr
            ? (args.pooled_scales_base +
               static_cast<std::uint64_t>(slot) * args.pooled_scale_slot_stride +
               static_cast<std::uint64_t>(args.state_index) * args.pooled_scale_layer_stride)
            : nullptr;
    bf16_t* partial = args.partial_base +
        static_cast<std::uint64_t>(slot) * args.partial_slot_stride +
        static_cast<std::uint64_t>(args.state_index) * args.partial_layer_stride;
    uint32_t* pool_count_ptr = args.pool_count_base +
        static_cast<std::uint64_t>(slot) * args.count_slot_stride +
        static_cast<std::uint64_t>(args.state_index) * args.count_layer_stride;
    uint32_t* partial_count_ptr = args.partial_count_base +
        static_cast<std::uint64_t>(slot) * args.count_slot_stride +
        static_cast<std::uint64_t>(args.state_index) * args.count_layer_stride;

    __shared__ float scratch[kThreads];
    __shared__ float normed[kQsaHeadDim];

    const uint32_t pending = *partial_count_ptr;
    const uint32_t pool_start = *pool_count_ptr;

    uint32_t head = 0u;
    uint32_t body = 0u;
    uint32_t tail = 0u;
    bool partial_only = false;
    if (pending != 0u && rows_here < cr - pending) {
        partial_only = true;
    } else {
        head = pending == 0u ? 0u : cr - pending;
        body = (rows_here - head) / cr;
        tail = rows_here - head - body * cr;
    }
    const uint32_t head_units = head != 0u ? 1u : 0u;
    const uint32_t body_end = head_units + body;
    const uint32_t tail_unit = head != 0u ? 0u : body_end;

    if (partial_only) {
        if (unit == 0u) {
            for (uint32_t i = 0u; i < rows_here; ++i)
                partial[(pending + i) * args.head_dim + d] =
                    args.raw_keys[static_cast<std::uint64_t>(row_begin + i) *
                                      args.raw_row_stride + d];
        }
        return;
    }

    if (head != 0u && unit == 0u) {
        float sum = 0.0f;
        for (uint32_t i = 0u; i < pending; ++i)
            sum += bf16_value(partial + static_cast<std::uint64_t>(i) * args.head_dim + d);
        for (uint32_t i = 0u; i < head; ++i)
            sum += bf16_value(args.raw_keys +
                              static_cast<std::uint64_t>(row_begin + i) *
                                  args.raw_row_stride + d);
        const float mean = sum / static_cast<float>(cr);
        const float square = block_sum(scratch, mean * mean);
        __syncthreads();
        const float inv = qsa_pooled_key_inv_rms(square, args.head_dim, args.eps);
        normed[d] = qsa_pooled_key_norm_elem(mean, inv, args.norm_weight, d);
        __syncthreads();
        if (pool_start < args.max_blocks) {
            const uint32_t position = args.positions[row_begin + head - 1u];
            const float start = position >= cr - 1u
                                    ? static_cast<float>(position - (cr - 1u))
                                    : 0.0f;
            const float val = qsa_rope_value(
                normed, d, args.rotary_dim, start, args.position_scale,
                args.inv_freq, args.theta);
            qsa_store_pooled_block(pooled, pooled_scales, pool_start, args.head_dim,
                                   args.index_dtype, val, scratch, d);
        }
    }

    if (unit >= head_units && unit < body_end) {
        const uint32_t k = unit - head_units;
        const uint32_t block_row = row_begin + head + k * cr;
        float sum = 0.0f;
        for (uint32_t i = 0u; i < cr; ++i)
            sum += bf16_value(args.raw_keys +
                              static_cast<std::uint64_t>(block_row + i) *
                                  args.raw_row_stride + d);
        const float mean = sum / static_cast<float>(cr);
        const float square = block_sum(scratch, mean * mean);
        __syncthreads();
        const float inv = qsa_pooled_key_inv_rms(square, args.head_dim, args.eps);
        normed[d] = qsa_pooled_key_norm_elem(mean, inv, args.norm_weight, d);
        __syncthreads();
        const uint32_t pool_index = pool_start + head_units + k;
        if (pool_index < args.max_blocks) {
            const uint32_t position = args.positions[block_row + cr - 1u];
            const float start = position >= cr - 1u
                                    ? static_cast<float>(position - (cr - 1u))
                                    : 0.0f;
            const float val = qsa_rope_value(
                normed, d, args.rotary_dim, start, args.position_scale,
                args.inv_freq, args.theta);
            qsa_store_pooled_block(pooled, pooled_scales, pool_index, args.head_dim,
                                   args.index_dtype, val, scratch, d);
        }
    }

    if (unit == tail_unit && (tail != 0u || (head_units + body) != 0u)) {
        const uint32_t tail_row = row_begin + head + body * cr;
        for (uint32_t i = 0u; i < tail; ++i)
            partial[i * args.head_dim + d] =
                args.raw_keys[static_cast<std::uint64_t>(tail_row + i) *
                                  args.raw_row_stride + d];
        if (body != 0u) {
            const uint32_t last_block_row = row_begin + head + (body - 1u) * cr;
            for (uint32_t i = tail; i < cr; ++i)
                partial[i * args.head_dim + d] =
                    args.raw_keys[static_cast<std::uint64_t>(last_block_row + i) *
                                      args.raw_row_stride + d];
        } else if (head != 0u) {
            for (uint32_t i = tail; i < cr; ++i) {
                if (i < pending) continue;
                partial[i * args.head_dim + d] =
                    args.raw_keys[static_cast<std::uint64_t>(row_begin + i - pending) *
                                      args.raw_row_stride + d];
            }
        }
    }
}

__global__ __launch_bounds__(kThreads) void qsa_key_cache_coarse_blocks_kernel(
    QsaKeyCacheBatchArgs args) {
    const uint32_t d = threadIdx.x;
    const ::shelf::runtime::DeviceRequestDescriptor request = args.requests[blockIdx.y];
    const uint32_t slot = request.request_handle.slot;
    if (slot >= args.max_sequences || args.coarse_base == nullptr ||
        args.max_coarse_blocks == 0u) {
        return;
    }
    const uint32_t row_begin = request.row_begin;
    const uint32_t row_end = row_begin + request.row_count < args.actual_rows
                                 ? row_begin + request.row_count
                                 : args.actual_rows;
    if (row_end <= row_begin) return;
    const uint32_t rows_here = row_end - row_begin;
    const uint32_t cr = args.compress_ratio;
    if (cr < 2u) return;
    const uint32_t* pool_count_ptr = args.pool_count_base +
        static_cast<std::uint64_t>(slot) * args.count_slot_stride +
        static_cast<std::uint64_t>(args.state_index) * args.count_layer_stride;
    const uint32_t* partial_count_ptr = args.partial_count_base +
        static_cast<std::uint64_t>(slot) * args.count_slot_stride +
        static_cast<std::uint64_t>(args.state_index) * args.count_layer_stride;
    const uint32_t pending = *partial_count_ptr;
    const uint32_t pool_start = *pool_count_ptr;
    if (pending != 0u && rows_here < cr - pending) return;
    const uint32_t head = pending == 0u ? 0u : cr - pending;
    const uint32_t body = (rows_here - head) / cr;
    uint32_t next_pool = pool_start + (head != 0u ? 1u : 0u) + body;
    if (next_pool > args.max_blocks) next_pool = args.max_blocks;
    const uint32_t c_begin = pool_start >> 4u;
    const uint32_t c_end = next_pool >> 4u;
    const uint32_t cg = c_begin + blockIdx.x;
    if (cg >= c_end || cg >= args.max_coarse_blocks) return;

    const std::uint64_t pooled_elem_off =
        static_cast<std::uint64_t>(slot) * args.pooled_slot_stride +
        static_cast<std::uint64_t>(args.state_index) * args.pooled_layer_stride;
    const bf16_t* pooled = args.index_dtype == kQsaIndexBf16
        ? (args.pooled_base + pooled_elem_off)
        : reinterpret_cast<const bf16_t*>(
              reinterpret_cast<const uint8_t*>(args.pooled_base) + pooled_elem_off);
    const uint16_t* pooled_scales = args.pooled_scales_base != nullptr
        ? (args.pooled_scales_base +
           static_cast<std::uint64_t>(slot) * args.pooled_scale_slot_stride +
           static_cast<std::uint64_t>(args.state_index) * args.pooled_scale_layer_stride)
        : nullptr;
    bf16_t* coarse = args.coarse_base +
        static_cast<std::uint64_t>(slot) * args.coarse_slot_stride +
        static_cast<std::uint64_t>(args.state_index) * args.coarse_layer_stride;
    const uint32_t b0 = cg << 4u;
    float kmax = qsa_load_pooled_elem(
        pooled, pooled_scales, b0, args.head_dim, args.index_dtype, d);
    float kmin = kmax;
#pragma unroll
    for (uint32_t bi = 1u; bi < 16u; ++bi) {
        const float kv = qsa_load_pooled_elem(
            pooled, pooled_scales, b0 + bi, args.head_dim, args.index_dtype, d);
        kmax = fmaxf(kmax, kv);
        kmin = fminf(kmin, kv);
    }
    bf16_t* cdst = coarse + static_cast<std::uint64_t>(cg) * 2u * args.head_dim;
    cdst[d] = bf16_from(kmax);
    cdst[args.head_dim + d] = bf16_from(kmin);
}

__global__ void qsa_key_cache_counts_kernel(QsaKeyCacheBatchArgs args) {
    if (threadIdx.x != 0u) return;
    const ::shelf::runtime::DeviceRequestDescriptor request = args.requests[blockIdx.x];
    const uint32_t slot = request.request_handle.slot;
    if (slot >= args.max_sequences) return;
    const uint32_t row_begin = request.row_begin;
    const uint32_t row_end = row_begin + request.row_count < args.actual_rows
                                 ? row_begin + request.row_count
                                 : args.actual_rows;
    if (row_end <= row_begin) return;
    const uint32_t rows_here = row_end - row_begin;
    const uint32_t cr = args.compress_ratio;
    if (cr < 2u) return;
    uint32_t* pool_count_ptr = args.pool_count_base +
        static_cast<std::uint64_t>(slot) * args.count_slot_stride +
        static_cast<std::uint64_t>(args.state_index) * args.count_layer_stride;
    uint32_t* partial_count_ptr = args.partial_count_base +
        static_cast<std::uint64_t>(slot) * args.count_slot_stride +
        static_cast<std::uint64_t>(args.state_index) * args.count_layer_stride;
    const uint32_t pending = *partial_count_ptr;
    const uint32_t pool_start = *pool_count_ptr;
    if (pending != 0u && rows_here < cr - pending) {
        *partial_count_ptr = pending + rows_here;
        return;
    }
    const uint32_t head = pending == 0u ? 0u : cr - pending;
    const uint32_t body = (rows_here - head) / cr;
    const uint32_t tail = rows_here - head - body * cr;
    uint32_t next_pool = pool_start + (head != 0u ? 1u : 0u) + body;
    if (next_pool > args.max_blocks) next_pool = args.max_blocks;
    *pool_count_ptr = next_pool;
    *partial_count_ptr = tail;
}


__global__ __launch_bounds__(kQsaHeadDim) void qsa_key_cache_kernel(
    QsaKeyCacheArgs args) {
    const uint32_t d = threadIdx.x;
    __shared__ float scratch[kQsaHeadDim];
    __shared__ float normed[kQsaHeadDim];
    uint32_t partial_count = *args.partial_count;
    uint32_t pool_count = *args.pool_count;
    for (uint32_t row = 0; row < args.rows; ++row) {
        const shelf::bf16_t* raw =
            args.raw_keys + static_cast<std::uint64_t>(row) * args.head_dim;
        args.partial[static_cast<std::uint64_t>(partial_count) * args.head_dim + d] =
            raw[d];
        ++partial_count;
        __syncthreads();
        if (partial_count == args.compress_ratio) {
            float mean = 0.0f;
            for (uint32_t t = 0; t < args.compress_ratio; ++t) {
                mean += bf16_value(args.partial +
                                   static_cast<std::uint64_t>(t) * args.head_dim + d);
            }
            mean /= static_cast<float>(args.compress_ratio);
            const float square = block_sum(scratch, mean * mean);
            __syncthreads();
            const float inv = qsa_pooled_key_inv_rms(square, args.head_dim, args.eps);
            normed[d] = qsa_pooled_key_norm_elem(mean, inv, args.norm_weight, d);
            __syncthreads();
            if (pool_count < args.max_blocks) {
                const uint32_t start =
                    args.positions[row] >= args.compress_ratio - 1u
                        ? args.positions[row] - (args.compress_ratio - 1u)
                        : 0u;
                const float val = qsa_rope_value(
                    normed, d, args.rotary_dim, static_cast<float>(start),
                    args.position_scale, args.inv_freq, args.theta);
                qsa_store_pooled_block(args.pooled, args.pooled_scales, pool_count,
                                       args.head_dim, args.index_dtype, val, scratch, d);
                ++pool_count;
            }
            partial_count = 0;
            __syncthreads();
        }
    }
    if (d == 0u) {
        *args.partial_count = partial_count;
        *args.pool_count = pool_count;
    }
}

}  // namespace

hipError_t launch_qsa_key_cache(const QsaKeyCacheArgs& args, hipStream_t stream) {
    if (args.raw_keys == nullptr || args.norm_weight == nullptr ||
        args.positions == nullptr || args.pooled == nullptr || args.partial == nullptr ||
        args.pool_count == nullptr || args.partial_count == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.rows == 0u || args.max_blocks == 0u || args.head_dim != kQsaHeadDim ||
        args.compress_ratio == 0u || args.compress_ratio > 4u ||
        args.rotary_dim == 0u || (args.rotary_dim & 1u) != 0u ||
        args.rotary_dim > args.head_dim || args.position_scale < 1.0f ||
        args.position_scale > 8.0f || args.index_dtype > kQsaIndexInt8Scaled ||
        (args.index_dtype == kQsaIndexInt8Scaled && args.pooled_scales == nullptr)) {
        return hipErrorInvalidValue;
    }
    qsa_key_cache_kernel<<<1, kQsaHeadDim, 0, stream>>>(args);
    return hipGetLastError();
}


namespace {

bool key_cache_batch_valid(const QsaKeyCacheBatchArgs& args) {
    if (args.raw_keys == nullptr || args.norm_weight == nullptr ||
        args.positions == nullptr ||
        args.pooled_base == nullptr || args.partial_base == nullptr ||
        args.pool_count_base == nullptr || args.partial_count_base == nullptr) {
        return false;
    }
    if (args.requests == nullptr) {
        if (args.replay_rows == 0u || args.raw_row_map == nullptr) return false;
    } else if (args.num_requests == 0u) {
        return false;
    }
    if (args.actual_rows == 0u || args.max_sequences == 0u ||
        args.max_blocks == 0u || args.head_dim != kQsaHeadDim ||
        args.compress_ratio == 0u || args.compress_ratio > 4u ||
        args.rotary_dim == 0u || (args.rotary_dim & 1u) != 0u ||
        args.rotary_dim > args.head_dim || args.position_scale < 1.0f ||
        args.position_scale > 8.0f || args.raw_row_stride < args.head_dim ||
        args.pooled_layer_stride == 0u ||
        args.state_index >= args.pooled_slot_stride / args.pooled_layer_stride ||
        args.pooled_layer_stride < static_cast<std::uint64_t>(args.max_blocks) * args.head_dim ||
        args.partial_layer_stride == 0u ||
        args.state_index >= args.partial_slot_stride / args.partial_layer_stride ||
        args.partial_layer_stride <
            static_cast<std::uint64_t>(args.compress_ratio) * args.head_dim ||
        args.count_layer_stride == 0u ||
        args.state_index >= args.count_slot_stride / args.count_layer_stride ||
        args.index_dtype > kQsaIndexInt8Scaled ||
        (args.index_dtype == kQsaIndexInt8Scaled &&
         (args.pooled_scales_base == nullptr ||
          args.pooled_scale_layer_stride == 0u ||
          args.state_index >= args.pooled_scale_slot_stride / args.pooled_scale_layer_stride ||
          args.pooled_scale_layer_stride < args.max_blocks))) {
        return false;
    }
    return true;
}

}  // namespace

hipError_t launch_qsa_coarse_rebuild(const QsaCoarseRebuildArgs& args, hipStream_t stream) {
    if (args.pooled_base == nullptr || args.coarse_base == nullptr ||
        args.num_qsa_states == 0u || args.coarse_blocks == 0u ||
        args.max_coarse_blocks == 0u || args.head_dim != kQsaHeadDim ||
        args.index_dtype > kQsaIndexInt8Scaled ||
        (args.index_dtype == kQsaIndexInt8Scaled && args.pooled_scales_base == nullptr)) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(args.coarse_blocks, args.num_qsa_states);
    qsa_coarse_rebuild_kernel<<<grid, kQsaHeadDim, 0, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_qsa_key_cache_batch(const QsaKeyCacheBatchArgs& args,
                                      hipStream_t stream) {
    if (!key_cache_batch_valid(args)) return hipErrorInvalidValue;
    const uint32_t grid = args.requests != nullptr ? args.num_requests : 1u;
    qsa_key_cache_batch_kernel<<<grid, kQsaHeadDim, 0, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_qsa_decode_prep(const QsaKeyCacheBatchArgs& args,
                                  const QsaDecodePrep& prep,
                                  hipStream_t stream) {
    if (!key_cache_batch_valid(args) || args.requests == nullptr ||
        prep.query == nullptr || prep.query_norm == nullptr || prep.output == nullptr ||
        args.actual_rows != args.num_requests ||
        prep.query_stride < 4u * kQsaHeadDim || prep.output_stride < 4u * kQsaHeadDim) {
        return hipErrorInvalidValue;
    }
    qsa_decode_prep_kernel<<<dim3(args.num_requests, 5u), kQsaHeadDim, 0, stream>>>(args, prep);
    return hipGetLastError();
}

hipError_t launch_qsa_key_cache_blocks(const QsaKeyCacheBatchArgs& args,
                                       hipStream_t stream) {
    if (!key_cache_batch_valid(args) || args.requests == nullptr || args.partial_history != nullptr) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = (args.actual_rows + args.compress_ratio - 1u) /
                                args.compress_ratio +
                            1u;
    const dim3 grid(blocks, args.num_requests);
    qsa_key_cache_blocks_kernel<<<grid, kQsaHeadDim, 0, stream>>>(args);
    if (args.coarse_base != nullptr && args.max_coarse_blocks > 0u) {
        const uint32_t coarse_units = (blocks + 15u) / 16u + 1u;
        const dim3 cgrid(coarse_units, args.num_requests);
        qsa_key_cache_coarse_blocks_kernel<<<cgrid, kQsaHeadDim, 0, stream>>>(args);
    }
    qsa_key_cache_counts_kernel<<<args.num_requests, 1, 0, stream>>>(args);
    return hipGetLastError();
}

#if defined(SHELF_GPU_MCU_HSACO)
extern "C" __global__ __launch_bounds__(128)
void shelf_gpu_mcu_qsa_prep_qkv_kv_append_b1(
    const ::shelf::runtime::gpu_mcu::McuQsaPrepQkvKvAppendArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    const uint32_t bx = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (bx == 0u) {
        qsa_update_keys(a->key_cache);
        ::shelf::runtime::gpu_mcu::mcu_chain_done();
        return;
    }
    if (bx <= 4u) {
        const uint32_t head = bx - 1u;
        const auto request = a->key_cache.requests[0];
        const uint32_t row = request.row_begin;
        if (request.row_count == 1u && row < a->key_cache.actual_rows) {
            const bf16_t* x =
                a->prep.query + static_cast<std::size_t>(row) * a->prep.query_stride +
                head * kQsaHeadDim;
            __shared__ float normed[kQsaHeadDim];
            if (tid < 32u) {
                const uint32_t base = tid * 4u;
                const float x0 = bf16_value(x + base);
                const float x1 = bf16_value(x + base + 1u);
                const float x2 = bf16_value(x + base + 2u);
                const float x3 = bf16_value(x + base + 3u);
                float sum0 = __fmaf_rn(x2, x2, x0 * x0);
                float sum1 = __fmaf_rn(x3, x3, x1 * x1);
                const float total =
                    __shfl(detail::rms_wave_reduce_sum(sum0 + sum1), 0, 32);
                float inv = rsqrtf(total / static_cast<float>(kQsaHeadDim) + a->prep.query_eps);
                if (__builtin_expect(
                        detail::rms_needs_scaling(total, kQsaHeadDim, a->prep.query_eps), 0)) {
                    float m = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                    const float max_abs = detail::rms_scale(
                        __shfl(detail::rms_wave_reduce_max(m), 0, 32), a->prep.query_eps);
                    if (isfinite(max_abs) && max_abs > 0.0f) {
                        const float s0 = x0 / max_abs;
                        const float s1 = x1 / max_abs;
                        const float s2 = x2 / max_abs;
                        const float s3 = x3 / max_abs;
                        float ss = __fmaf_rn(s2, s2, s0 * s0) + __fmaf_rn(s3, s3, s1 * s1);
                        const float stotal = __shfl(detail::rms_wave_reduce_sum(ss), 0, 32);
                        const float seps = (a->prep.query_eps / max_abs) / max_abs;
                        inv = rsqrtf(stotal / static_cast<float>(kQsaHeadDim) + seps) / max_abs;
                    }
                }
                const float vals[4] = {x0, x1, x2, x3};
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const bf16_t rounded = bf16_from(
                        (vals[j] * inv) * (1.0f + bf16_value(a->prep.query_norm + base + j)));
                    normed[base + j] = bf16_value(&rounded);
                }
            }
            __syncthreads();
            bf16_t* dst =
                a->prep.output + static_cast<std::size_t>(row) * a->prep.output_stride +
                head * kQsaHeadDim;
            qsa_rope_store(dst, normed, tid, a->key_cache.rotary_dim,
                           static_cast<float>(a->key_cache.positions[row]),
                           a->key_cache.position_scale, a->key_cache.inv_freq,
                           a->key_cache.theta);
        }
        ::shelf::runtime::gpu_mcu::mcu_chain_done();
        return;
    }

    __shared__ float scratch[128];
    __shared__ float normed256[256];
    __shared__ float s_cos[64];
    __shared__ float s_sin[64];
    const uint32_t rotary = a->rope_rotary_dim;
    const uint32_t half = rotary >> 1u;
    const uint32_t pos = a->row_positions[0];
    if (tid < half) {
        const double freq = a->rope_inv_freq != nullptr
            ? a->rope_inv_freq[tid]
            : 1.0 / pow(static_cast<double>(a->rope_theta),
                        static_cast<double>(tid) / static_cast<double>(half));
        const double angle = static_cast<double>(pos) * freq;
        double sn = 0.0;
        double cs = 0.0;
        sincos(angle, &sn, &cs);
        s_cos[tid] = static_cast<float>(cs) * a->rope_attention_factor;
        s_sin[tid] = static_cast<float>(sn) * a->rope_attention_factor;
    }

    if (bx >= 5u && bx < 21u) {
        const uint32_t h = bx - 5u;
        const bf16_t* q_src = a->q_raw + h * 512u;
        const bf16_t* g_src = q_src + 256u;
        bf16_t* g_dst = a->gate_out + h * 256u;
        bf16_t* q_dst = a->q_out + h * 256u;
        g_dst[tid] = g_src[tid];
        g_dst[tid + 128u] = g_src[tid + 128u];
        const float x0 = bf16_value(q_src + tid);
        const float x1 = bf16_value(q_src + tid + 128u);
        const float sq = block_sum(scratch, x0 * x0 + x1 * x1);
        __syncthreads();
        const float inv = rsqrtf(sq * (1.0f / 256.0f) + a->qk_eps);
        const bf16_t b0 = bf16_from((x0 * inv) * (1.0f + bf16_value(a->q_norm_weight + tid)));
        const bf16_t b1 = bf16_from((x1 * inv) * (1.0f + bf16_value(a->q_norm_weight + tid + 128u)));
        normed256[tid] = bf16_value(&b0);
        normed256[tid + 128u] = bf16_value(&b1);
        __syncthreads();
        if (tid < half) {
            q_dst[tid] = bf16_from(normed256[tid] * s_cos[tid] -
                                   normed256[tid + half] * s_sin[tid]);
        } else if (tid < rotary) {
            const uint32_t i = tid - half;
            q_dst[tid] = bf16_from(normed256[tid] * s_cos[i] +
                                   normed256[i] * s_sin[i]);
        } else {
            q_dst[tid] = b0;
        }
        q_dst[tid + 128u] = b1;
        ::shelf::runtime::gpu_mcu::mcu_chain_done();
        return;
    }

    if (bx >= 21u && bx < 21u + a->kv_heads) {
        const uint32_t kh = bx - 21u;
        const bf16_t* k_src = a->k_raw + kh * 256u;
        const bf16_t* v_src = a->v_raw + kh * 256u;
        const float x0 = bf16_value(k_src + tid);
        const float x1 = bf16_value(k_src + tid + 128u);
        const float sq = block_sum(scratch, x0 * x0 + x1 * x1);
        __syncthreads();
        const float inv = rsqrtf(sq * (1.0f / 256.0f) + a->qk_eps);
        const bf16_t b0 = bf16_from((x0 * inv) * (1.0f + bf16_value(a->k_norm_weight + tid)));
        const bf16_t b1 = bf16_from((x1 * inv) * (1.0f + bf16_value(a->k_norm_weight + tid + 128u)));
        normed256[tid] = bf16_value(&b0);
        normed256[tid + 128u] = bf16_value(&b1);
        __syncthreads();
        __shared__ bf16_t k_bf[256];
        if (tid < half) {
            k_bf[tid] = bf16_from(normed256[tid] * s_cos[tid] -
                                  normed256[tid + half] * s_sin[tid]);
        } else if (tid < rotary) {
            const uint32_t i = tid - half;
            k_bf[tid] = bf16_from(normed256[tid] * s_cos[i] +
                                  normed256[i] * s_sin[i]);
        } else {
            k_bf[tid] = b0;
        }
        k_bf[tid + 128u] = b1;
        __syncthreads();

        const uint32_t slot = a->row_sequence_slots[0];
        if (slot < a->max_sequences) {
            const uint32_t page_idx = pos / a->page_tokens;
            if (page_idx < a->block_table_stride) {
                const uint32_t page = a->block_tables[
                    static_cast<uint64_t>(slot) * a->block_table_stride + page_idx];
                if (page < a->num_pages) {
                    const uint32_t tok_in_page = pos % a->page_tokens;
                    const auto dtype = static_cast<KVCacheDType>(a->kv_dtype);
                    if (dtype == KVCacheDType::ROTG4) {
                        const uint32_t warp = tid >> 5u;
                        const uint32_t lane = tid & 31u;
                        if (warp < 2u) {
                            const bool is_v = (warp == 1u);
                            const uint32_t vram_pages =
                                a->vram_num_pages != 0u ? a->vram_num_pages : a->num_pages;
                            const bool is_host = (page >= vram_pages);
                            const uint32_t local_page = is_host ? (page - vram_pages) : page;
                            const uint32_t stride_pages = is_host ? a->host_num_pages : vram_pages;
                            if (!is_host || (a->k_host_pool != nullptr && a->v_host_pool != nullptr &&
                                             local_page < a->host_num_pages)) {
                                const uint32_t salt =
                                    is_v ? detail::rotg4::kSaltVO : detail::rotg4::kSaltKQ;
                                const bf16_t* vec_src = (is_v ? v_src : k_bf) + lane * 8u;
                                float xv[8];
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    const float raw =
                                        __bfloat162float(__ushort_as_bfloat16(vec_src[j].data));
                                    const float val = (vec_src[j].data & 0x7F80u) == 0x7F80u
                                                          ? 0.0f
                                                          : fminf(65504.0f, fmaxf(-65504.0f, raw));
                                    xv[j] = val * detail::rotg4::sign_of(lane * 8u + j, salt);
                                }
                                detail::rotg4::wht32_warp(xv, lane);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    xv[j] = fminf(65504.0f, fmaxf(-65504.0f, xv[j]));
                                }
                                if (pos < a->rotg4_format.sink_tokens &&
                                    a->page_sink_ids != nullptr && a->sink_slots > 0u &&
                                    tok_in_page < a->sink_slot_tokens) {
                                    const uint32_t sid = a->page_sink_ids[page];
                                    if (sid < a->sink_slots) {
                                        uint16_t* sink_base =
                                            is_v ? a->v_sink_pool : a->k_sink_pool;
                                        if (sink_base != nullptr) {
                                            const uint64_t sink_elems_tok =
                                                static_cast<uint64_t>(a->kv_heads) * 256u;
                                            const uint64_t sink_elems_slot =
                                                static_cast<uint64_t>(a->sink_slot_tokens) *
                                                sink_elems_tok;
                                            const uint64_t sink_elems_layer =
                                                static_cast<uint64_t>(a->sink_slots) *
                                                sink_elems_slot;
                                            uint16_t* dst = sink_base +
                                                static_cast<uint64_t>(a->kv_layer) *
                                                    sink_elems_layer +
                                                static_cast<uint64_t>(sid) * sink_elems_slot +
                                                static_cast<uint64_t>(tok_in_page) *
                                                    sink_elems_tok +
                                                static_cast<uint64_t>(kh) * 256u + lane * 8u;
                                            uint16_t hbuf[8];
#pragma unroll
                                            for (uint32_t j = 0u; j < 8u; ++j) {
                                                hbuf[j] = __half_as_ushort(__float2half(xv[j]));
                                            }
                                            __builtin_memcpy(dst, hbuf, sizeof(hbuf));
                                        }
                                    }
                                }
                                const uint64_t vec_idx =
                                    ((static_cast<uint64_t>(local_page) * a->page_tokens +
                                      tok_in_page) *
                                     a->kv_heads) +
                                    kh;
                                const uint64_t vecs_per_layer =
                                    static_cast<uint64_t>(stride_pages) * a->page_tokens *
                                    a->kv_heads;
                                const uint64_t global_vec =
                                    static_cast<uint64_t>(a->kv_layer) * vecs_per_layer + vec_idx;
                                uint8_t* dst_k =
                                    is_host ? a->k_host_pool : static_cast<uint8_t*>(a->k_pool);
                                uint8_t* dst_v =
                                    is_host ? a->v_host_pool : static_cast<uint8_t*>(a->v_pool);
                                if (is_v) {
                                    detail::rotg4::encode_rotg4_warp<4u>(
                                        xv, lane, dst_v + global_vec * 136ull);
                                } else if (a->rotg4_format.k_bits == 5u) {
                                    detail::rotg4::encode_rotg4_warp<5u>(
                                        xv, lane, dst_k + global_vec * 168ull);
                                } else {
                                    detail::rotg4::encode_rotg4_warp<4u>(
                                        xv, lane, dst_k + global_vec * 136ull);
                                }
                            }
                        }
                    } else if (dtype == KVCacheDType::BF16) {
                        const uint64_t vec_idx =
                            ((static_cast<uint64_t>(a->kv_layer) * a->num_pages + page) *
                                 a->page_tokens +
                             tok_in_page) *
                                a->kv_heads +
                            kh;
                        bf16_t* k_dst = static_cast<bf16_t*>(a->k_pool) + vec_idx * 256ull;
                        bf16_t* v_dst = static_cast<bf16_t*>(a->v_pool) + vec_idx * 256ull;
                        k_dst[tid] = k_bf[tid];
                        k_dst[tid + 128u] = k_bf[tid + 128u];
                        v_dst[tid] = v_src[tid];
                        v_dst[tid + 128u] = v_src[tid + 128u];
                    } else if (dtype == KVCacheDType::FP8_E4M3) {
                        const float kv0 = bf16_value(k_bf + tid);
                        const float kv1 = bf16_value(k_bf + tid + 128u);
                        const float vv0 = bf16_value(v_src + tid);
                        const float vv1 = bf16_value(v_src + tid + 128u);
                        const float km = block_max(scratch, fmaxf(fabsf(kv0), fabsf(kv1)));
                        __syncthreads();
                        const float vm = block_max(scratch, fmaxf(fabsf(vv0), fabsf(vv1)));
                        __syncthreads();
                        const float k_sc = km == 0.0f ? 1.0f : (km / 448.0f);
                        const float v_sc = vm == 0.0f ? 1.0f : (vm / 448.0f);
                        const uint64_t vec_idx =
                            ((static_cast<uint64_t>(a->kv_layer) * a->num_pages + page) *
                                 a->page_tokens +
                             tok_in_page) *
                                a->kv_heads +
                            kh;
                        if (tid == 0u) {
                            a->k_scales[vec_idx] = k_sc;
                            a->v_scales[vec_idx] = v_sc;
                        }
                        auto* k_dst = static_cast<uint8_t*>(a->k_pool) + vec_idx * 256ull;
                        auto* v_dst = static_cast<uint8_t*>(a->v_pool) + vec_idx * 256ull;
                        k_dst[tid] = __hip_cvt_float_to_fp8(kv0 / k_sc, __HIP_SATFINITE, __HIP_E4M3);
                        k_dst[tid + 128u] = __hip_cvt_float_to_fp8(kv1 / k_sc, __HIP_SATFINITE, __HIP_E4M3);
                        v_dst[tid] = __hip_cvt_float_to_fp8(vv0 / v_sc, __HIP_SATFINITE, __HIP_E4M3);
                        v_dst[tid + 128u] = __hip_cvt_float_to_fp8(vv1 / v_sc, __HIP_SATFINITE, __HIP_E4M3);
                    }
                }
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}
#endif

}  // namespace shelf::kernel
