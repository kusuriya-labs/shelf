#include <shelf/kernels/dflash2/rope.h>
#include "detail/rope_device.h"
#include <shelf/kernels/optimized/detail/vector_io.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace shelf::kernel {

using namespace ::shelf::kernel::detail;

namespace {

__global__ void dflash2_rope_kernel(
    const bf16* input,
    uint32_t input_row_stride,
    bf16* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t head_dim,
    uint32_t position_start,
    float theta) {
    const uint32_t row = blockIdx.y;
    const uint32_t head = blockIdx.x;
    const uint32_t pair = threadIdx.x;
    const uint32_t half = head_dim / 2u;
    if (row >= rows || pair >= half) return;

    const uint32_t base = head * head_dim;
    const bf16* src = input + static_cast<std::size_t>(row) * input_row_stride + base;
    bf16* dst = output + static_cast<std::size_t>(row) * output_row_stride + base;

    detail::dflash2_rope_pair_body(src, dst, pair, head_dim, position_start + row, theta);
}

__global__ void dflash2_rope_positions_kernel(
    const bf16* input,
    uint32_t input_row_stride,
    bf16* output,
    uint32_t output_row_stride,
    const DFlash2RequestDescriptor* requests,
    uint32_t head_dim,
    float theta) {
    const DFlash2RequestDescriptor& request = requests[blockIdx.z];
    const uint32_t row = blockIdx.y;
    const uint32_t head = blockIdx.x;
    const uint32_t pair = threadIdx.x;
    const uint32_t half = head_dim / 2u;
    if (row >= request.block_rows || pair >= half) return;

    const uint32_t scratch_row = request.row_begin + row;
    const uint32_t base = head * head_dim;
    const bf16* src = input + static_cast<std::size_t>(scratch_row) * input_row_stride + base;
    bf16* dst = output + static_cast<std::size_t>(scratch_row) * output_row_stride + base;

    detail::dflash2_rope_pair_body(src, dst, pair, head_dim,
                                   request.block_position_start + row, theta);
}

__device__ __forceinline__ float dflash2_pair_block_reduce_sum(float val, uint32_t num_pairs) {
    if ((num_pairs & 31u) != 0u) {
        __shared__ float scratch[256];
        scratch[threadIdx.x] = val;
        __syncthreads();
        for (uint32_t n = num_pairs; n > 1u; n = (n + 1u) / 2u) {
            if (threadIdx.x < n / 2u)
                scratch[threadIdx.x] += scratch[threadIdx.x + (n + 1u) / 2u];
            __syncthreads();
        }
        return scratch[0];
    }
    __shared__ float warp_sums[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t num_warps = (num_pairs + 31u) >> 5u;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor(val, off, 32);
    if (lane == 0u) warp_sums[warp] = val;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t w = 0u; w < num_warps; ++w) total += warp_sums[w];
    return total;
}

__device__ __forceinline__ void dflash2_norm_rope_head_body(
    const bf16* src,
    const bf16* weight,
    bf16* dst,
    uint32_t pair,
    uint32_t head_dim,
    uint32_t position,
    float eps,
    float theta,
    const double* inv_freq) {
    const uint32_t half = head_dim >> 1u;
    const float v1 = __bfloat162float(src[pair]);
    const float v2 = __bfloat162float(src[pair + half]);
    const float sum = dflash2_pair_block_reduce_sum(v1 * v1 + v2 * v2, half);
    const float inv = rsqrtf(sum / static_cast<float>(head_dim) + eps);
    const float n1 = __bfloat162float(__float2bfloat16(v1 * inv));
    const float n2 = __bfloat162float(__float2bfloat16(v2 * inv));
    const float x1 = __bfloat162float(__float2bfloat16(__bfloat162float(weight[pair]) * n1));
    const float x2 = __bfloat162float(__float2bfloat16(__bfloat162float(weight[pair + half]) * n2));
    detail::dflash2_rope_pair_values(x1, x2, dst, pair, head_dim, position, theta, inv_freq);
}

__global__ void dflash2_qk_norm_rope_kernel(
    const bf16* q_in,
    const bf16* q_weight,
    bf16* q_out,
    uint32_t q_heads,
    const bf16* k_in,
    const bf16* k_weight,
    bf16* k_out,
    uint32_t kv_heads,
    uint32_t rows,
    uint32_t head_dim,
    uint32_t position_start,
    float eps,
    float theta,
    const double* inv_freq) {
    const uint32_t row = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t pair = threadIdx.x;
    const uint32_t half = head_dim >> 1u;
    if (row >= rows || pair >= half) return;
    if (h < q_heads) {
        const std::size_t off =
            static_cast<std::size_t>(row) * (q_heads * head_dim) + h * head_dim;
        dflash2_norm_rope_head_body(
            q_in + off, q_weight, q_out + off, pair, head_dim, position_start + row,
            eps, theta, inv_freq);
    } else {
        const uint32_t kh = h - q_heads;
        if (kh >= kv_heads) return;
        const std::size_t off =
            static_cast<std::size_t>(row) * (kv_heads * head_dim) + kh * head_dim;
        dflash2_norm_rope_head_body(
            k_in + off, k_weight, k_out + off, pair, head_dim, position_start + row,
            eps, theta, inv_freq);
    }
}

__global__ void dflash2_qk_norm_rope_positions_kernel(
    const bf16* q_in,
    const bf16* q_weight,
    bf16* q_out,
    uint32_t q_heads,
    const bf16* k_in,
    const bf16* k_weight,
    bf16* k_out,
    uint32_t kv_heads,
    const DFlash2RequestDescriptor* requests,
    uint32_t head_dim,
    float eps,
    float theta,
    const double* inv_freq) {
    const DFlash2RequestDescriptor& request = requests[blockIdx.z];
    const uint32_t row = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t pair = threadIdx.x;
    const uint32_t half = head_dim >> 1u;
    if (row >= request.block_rows || pair >= half) return;
    const uint32_t scratch_row = request.row_begin + row;
    const uint32_t pos = request.block_position_start + row;
    if (h < q_heads) {
        const std::size_t off =
            static_cast<std::size_t>(scratch_row) * (q_heads * head_dim) + h * head_dim;
        dflash2_norm_rope_head_body(
            q_in + off, q_weight, q_out + off, pair, head_dim, pos, eps, theta, inv_freq);
    } else {
        const uint32_t kh = h - q_heads;
        if (kh >= kv_heads) return;
        const std::size_t off =
            static_cast<std::size_t>(scratch_row) * (kv_heads * head_dim) + kh * head_dim;
        dflash2_norm_rope_head_body(
            k_in + off, k_weight, k_out + off, pair, head_dim, pos, eps, theta, inv_freq);
    }
}

__global__ void dflash2_k_norm_rope_ring_append_kernel(
    const bf16* k_in,
    const bf16* v_in,
    const bf16* k_weight,
    bf16* k_ring,
    bf16* v_ring,
    uint32_t rows,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t capacity,
    uint32_t position_start,
    float eps,
    float theta,
    const double* inv_freq) {
    const uint32_t row = blockIdx.y;
    const uint32_t kh = blockIdx.x;
    const uint32_t pair = threadIdx.x;
    const uint32_t half = head_dim >> 1u;
    if (row >= rows || kh >= kv_heads || pair >= half) return;
    const uint32_t kv_features = kv_heads * head_dim;
    const uint32_t pos = position_start + row;
    const uint32_t slot = pos % capacity;
    const std::size_t src_off = static_cast<std::size_t>(row) * kv_features + kh * head_dim;
    const std::size_t dst_off = static_cast<std::size_t>(slot) * kv_features + kh * head_dim;
    dflash2_norm_rope_head_body(
        k_in + src_off, k_weight, k_ring + dst_off, pair, head_dim, pos, eps, theta, inv_freq);
    v_ring[dst_off + pair] = v_in[src_off + pair];
    v_ring[dst_off + pair + half] = v_in[src_off + pair + half];
}

constexpr uint32_t kRopeRingBatchChunk = 32u;

struct RopeKvRingAppendChunk {
    bf16* k_ring[kRopeRingBatchChunk];
    bf16* v_ring[kRopeRingBatchChunk];
    uint32_t row_begin[kRopeRingBatchChunk];
    uint32_t rows[kRopeRingBatchChunk];
    uint32_t position_start[kRopeRingBatchChunk];
};

__global__ void dflash2_k_norm_rope_ring_append_batch_kernel(
    const bf16* k_in,
    const bf16* v_in,
    const bf16* k_weight,
    RopeKvRingAppendChunk chunk,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t capacity,
    std::size_t layer_offset,
    float eps,
    float theta,
    const double* inv_freq) {
    const uint32_t entry_idx = blockIdx.z;
    const uint32_t row = blockIdx.y;
    const uint32_t kh = blockIdx.x;
    const uint32_t pair = threadIdx.x;
    const uint32_t half = head_dim >> 1u;
    if (row >= chunk.rows[entry_idx] || kh >= kv_heads || pair >= half) return;
    const uint32_t kv_features = kv_heads * head_dim;
    const uint32_t pos = chunk.position_start[entry_idx] + row;
    const uint32_t slot = pos % capacity;
    const std::size_t src_off =
        static_cast<std::size_t>(chunk.row_begin[entry_idx] + row) * kv_features + kh * head_dim;
    const std::size_t dst_off =
        layer_offset + static_cast<std::size_t>(slot) * kv_features + kh * head_dim;
    bf16* k_ring = chunk.k_ring[entry_idx];
    bf16* v_ring = chunk.v_ring[entry_idx];
    dflash2_norm_rope_head_body(
        k_in + src_off, k_weight, k_ring + dst_off, pair, head_dim, pos, eps, theta, inv_freq);
    v_ring[dst_off + pair] = v_in[src_off + pair];
    v_ring[dst_off + pair + half] = v_in[src_off + pair + half];
}

}  // namespace

hipError_t launch_dflash2_rope_bf16(
    const bf16_t* input,
    uint32_t input_row_stride,
    bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    uint32_t head_dim,
    uint32_t position_start,
    float theta,
    hipStream_t stream) {
    if (input == nullptr || output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (head_dim == 0u || head_dim % 2u != 0u || features == 0u ||
        features % head_dim != 0u) {
        return hipErrorInvalidValue;
    }
    if (rows == 0u) {
        return hipSuccess;
    }
    if (input_row_stride < features || output_row_stride < features) {
        return hipErrorInvalidValue;
    }
    const uint32_t heads = features / head_dim;
    dim3 grid(heads, rows);
    dflash2_rope_kernel<<<grid, head_dim / 2u, 0, stream>>>(
        reinterpret_cast<const bf16*>(input), input_row_stride,
        reinterpret_cast<bf16*>(output), output_row_stride, rows, head_dim, position_start,
        theta);
    return hipGetLastError();
}

hipError_t launch_dflash2_rope_positions_bf16(
    const bf16_t* input,
    uint32_t input_row_stride,
    bf16_t* output,
    uint32_t output_row_stride,
    const DFlash2RequestDescriptor* requests,
    uint32_t request_count,
    uint32_t max_block_rows,
    uint32_t features,
    uint32_t head_dim,
    float theta,
    hipStream_t stream) {
    if (input == nullptr || output == nullptr || requests == nullptr) {
        return hipErrorInvalidValue;
    }
    if (head_dim == 0u || head_dim % 2u != 0u || features == 0u ||
        features % head_dim != 0u) {
        return hipErrorInvalidValue;
    }
    if (request_count == 0u || max_block_rows == 0u) {
        return hipErrorInvalidValue;
    }
    if (input_row_stride < features || output_row_stride < features) {
        return hipErrorInvalidValue;
    }
    const uint32_t heads = features / head_dim;
    dim3 grid(heads, max_block_rows, request_count);
    dflash2_rope_positions_kernel<<<grid, head_dim / 2u, 0, stream>>>(
        reinterpret_cast<const bf16*>(input), input_row_stride,
        reinterpret_cast<bf16*>(output), output_row_stride, requests, head_dim, theta);
    return hipGetLastError();
}

hipError_t launch_dflash2_qk_norm_rope_bf16(
    const bf16_t* q_in,
    const bf16_t* q_weight,
    bf16_t* q_out,
    uint32_t q_heads,
    const bf16_t* k_in,
    const bf16_t* k_weight,
    bf16_t* k_out,
    uint32_t kv_heads,
    uint32_t rows,
    uint32_t head_dim,
    uint32_t position_start,
    float eps,
    float theta,
    const double* inv_freq,
    hipStream_t stream) {
    if (!q_in || !q_weight || !q_out || !k_in || !k_weight || !k_out) return hipErrorInvalidValue;
    if (head_dim == 0u || (head_dim & 1u) != 0u || head_dim > 512u || q_heads == 0u || kv_heads == 0u)
        return hipErrorNotSupported;
    if (rows == 0u) return hipSuccess;
    dim3 grid(q_heads + kv_heads, rows);
    dflash2_qk_norm_rope_kernel<<<grid, head_dim >> 1u, 0, stream>>>(
        reinterpret_cast<const bf16*>(q_in), reinterpret_cast<const bf16*>(q_weight),
        reinterpret_cast<bf16*>(q_out), q_heads,
        reinterpret_cast<const bf16*>(k_in), reinterpret_cast<const bf16*>(k_weight),
        reinterpret_cast<bf16*>(k_out), kv_heads,
        rows, head_dim, position_start, eps, theta, inv_freq);
    return hipGetLastError();
}

hipError_t launch_dflash2_qk_norm_rope_positions_bf16(
    const bf16_t* q_in,
    const bf16_t* q_weight,
    bf16_t* q_out,
    uint32_t q_heads,
    const bf16_t* k_in,
    const bf16_t* k_weight,
    bf16_t* k_out,
    uint32_t kv_heads,
    const DFlash2RequestDescriptor* requests,
    uint32_t request_count,
    uint32_t max_block_rows,
    uint32_t head_dim,
    float eps,
    float theta,
    const double* inv_freq,
    hipStream_t stream) {
    if (!q_in || !q_weight || !q_out || !k_in || !k_weight || !k_out || !requests)
        return hipErrorInvalidValue;
    if (head_dim == 0u || (head_dim & 1u) != 0u || head_dim > 512u ||
        q_heads == 0u || kv_heads == 0u || request_count == 0u || max_block_rows == 0u)
        return hipErrorNotSupported;
    dim3 grid(q_heads + kv_heads, max_block_rows, request_count);
    dflash2_qk_norm_rope_positions_kernel<<<grid, head_dim >> 1u, 0, stream>>>(
        reinterpret_cast<const bf16*>(q_in), reinterpret_cast<const bf16*>(q_weight),
        reinterpret_cast<bf16*>(q_out), q_heads,
        reinterpret_cast<const bf16*>(k_in), reinterpret_cast<const bf16*>(k_weight),
        reinterpret_cast<bf16*>(k_out), kv_heads,
        requests, head_dim, eps, theta, inv_freq);
    return hipGetLastError();
}

hipError_t launch_dflash2_k_norm_rope_ring_append_bf16(
    const bf16_t* k_in,
    const bf16_t* v_in,
    const bf16_t* k_weight,
    bf16_t* k_ring,
    bf16_t* v_ring,
    uint32_t rows,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t capacity,
    uint32_t position_start,
    float eps,
    float theta,
    const double* inv_freq,
    hipStream_t stream) {
    if (!k_in || !v_in || !k_weight || !k_ring || !v_ring) return hipErrorInvalidValue;
    if (head_dim == 0u || (head_dim & 1u) != 0u || head_dim > 512u ||
        kv_heads == 0u || capacity == 0u)
        return hipErrorNotSupported;
    if (rows == 0u) return hipSuccess;
    if (rows - 1u > UINT32_MAX - position_start) return hipErrorInvalidValue;
    if (rows > capacity) {
        const uint32_t skip = rows - capacity;
        const std::size_t offset = static_cast<std::size_t>(skip) * kv_heads * head_dim;
        k_in += offset;
        v_in += offset;
        position_start += skip;
        rows = capacity;
    }
    dim3 grid(kv_heads, rows);
    dflash2_k_norm_rope_ring_append_kernel<<<grid, head_dim >> 1u, 0, stream>>>(
        reinterpret_cast<const bf16*>(k_in), reinterpret_cast<const bf16*>(v_in),
        reinterpret_cast<const bf16*>(k_weight), reinterpret_cast<bf16*>(k_ring),
        reinterpret_cast<bf16*>(v_ring), rows, kv_heads, head_dim, capacity,
        position_start, eps, theta, inv_freq);
    return hipGetLastError();
}

hipError_t launch_dflash2_k_norm_rope_ring_append_batch_bf16(
    const bf16_t* k_in,
    const bf16_t* v_in,
    const bf16_t* k_weight,
    const DFlash2KvRingAppendEntry* entries,
    uint32_t entry_count,
    uint32_t max_rows_per_entry,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t capacity,
    std::size_t layer_offset,
    float eps,
    float theta,
    const double* inv_freq,
    hipStream_t stream) {
    if (!k_in || !v_in || !k_weight || !entries) return hipErrorInvalidValue;
    if (head_dim == 0u || (head_dim & 1u) != 0u || head_dim > 512u ||
        kv_heads == 0u || capacity == 0u)
        return hipErrorNotSupported;
    if (entry_count == 0u || max_rows_per_entry == 0u) return hipSuccess;
    for (uint32_t offset = 0u; offset < entry_count; offset += kRopeRingBatchChunk) {
        const uint32_t count = (entry_count - offset) < kRopeRingBatchChunk
            ? (entry_count - offset) : kRopeRingBatchChunk;
        RopeKvRingAppendChunk chunk{};
        uint32_t chunk_max_rows = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            const DFlash2KvRingAppendEntry& e = entries[offset + i];
            if (e.rows > max_rows_per_entry ||
                (e.rows != 0u && (!e.k_ring || !e.v_ring ||
                    e.rows - 1u > UINT32_MAX - e.position_start ||
                    e.rows - 1u > UINT32_MAX - e.row_begin))) return hipErrorInvalidValue;
            chunk.k_ring[i] = reinterpret_cast<bf16*>(e.k_ring);
            chunk.v_ring[i] = reinterpret_cast<bf16*>(e.v_ring);
            const uint32_t skip = e.rows > capacity ? e.rows - capacity : 0u;
            chunk.row_begin[i] = e.row_begin + skip;
            chunk.rows[i] = e.rows - skip;
            chunk.position_start[i] = e.position_start + skip;
            if (chunk.rows[i] > chunk_max_rows) chunk_max_rows = chunk.rows[i];
        }
        if (chunk_max_rows == 0u) continue;
        dim3 grid(kv_heads, chunk_max_rows, count);
        dflash2_k_norm_rope_ring_append_batch_kernel<<<grid, head_dim >> 1u, 0, stream>>>(
            reinterpret_cast<const bf16*>(k_in), reinterpret_cast<const bf16*>(v_in),
            reinterpret_cast<const bf16*>(k_weight), chunk, kv_heads, head_dim, capacity,
            layer_offset, eps, theta, inv_freq);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
    }
    return hipSuccess;
}

}
