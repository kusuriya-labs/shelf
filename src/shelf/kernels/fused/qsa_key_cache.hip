#include <shelf/kernels/fused/qsa_key_cache.h>
#include <shelf/kernels/fused/detail/qsa_common.h>
#include <shelf/kernels/optimized/qsa.h>
#include <shelf/kernels/optimized/detail/rmsnorm_device.h>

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

}  // namespace shelf::kernel
