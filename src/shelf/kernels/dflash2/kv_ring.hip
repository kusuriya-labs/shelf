#include <shelf/kernels/dflash2/kv_ring.h>
#include <shelf/kernels/optimized/detail/vector_io.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

using namespace ::shelf::kernel::detail;

constexpr uint32_t kKvRingThreads = 256u;

namespace {

__global__ void dflash2_kv_ring_append_kernel(
    const bf16* k_src,
    const bf16* v_src,
    bf16* k_ring,
    bf16* v_ring,
    uint32_t rows,
    uint32_t kv_features,
    uint32_t capacity,
    uint32_t position_start) {
    const std::size_t total = static_cast<std::size_t>(rows) * kv_features;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const uint32_t row = static_cast<uint32_t>(i / kv_features);
        const uint32_t feature = static_cast<uint32_t>(i % kv_features);
        const uint32_t slot = (position_start + row) % capacity;
        const std::size_t dst =
            static_cast<std::size_t>(slot) * kv_features + feature;
        k_ring[dst] = k_src[i];
        v_ring[dst] = v_src[i];
    }
}

constexpr uint32_t kKvRingBatchChunk = 32u;

struct KvRingAppendChunk {
    bf16* k_ring[kKvRingBatchChunk];
    bf16* v_ring[kKvRingBatchChunk];
    uint32_t row_begin[kKvRingBatchChunk];
    uint32_t rows[kKvRingBatchChunk];
    uint32_t position_start[kKvRingBatchChunk];
};

__global__ void dflash2_kv_ring_append_batch_kernel(
    const bf16* k_src,
    const bf16* v_src,
    KvRingAppendChunk chunk,
    uint32_t kv_features,
    uint32_t capacity,
    std::size_t layer_offset) {
    const uint32_t entry_idx = blockIdx.z;
    const uint32_t local_row = blockIdx.y;
    if (local_row >= chunk.rows[entry_idx]) return;

    const uint32_t src_row = chunk.row_begin[entry_idx] + local_row;
    const uint32_t slot = (chunk.position_start[entry_idx] + local_row) % capacity;
    const bf16* k_in = k_src + static_cast<std::size_t>(src_row) * kv_features;
    const bf16* v_in = v_src + static_cast<std::size_t>(src_row) * kv_features;
    bf16* k_out = chunk.k_ring[entry_idx] + layer_offset + static_cast<std::size_t>(slot) * kv_features;
    bf16* v_out = chunk.v_ring[entry_idx] + layer_offset + static_cast<std::size_t>(slot) * kv_features;

    const uint32_t col0 = (blockIdx.x * blockDim.x + threadIdx.x) * kVec;
    if (col0 >= kv_features) return;
    if (col0 + kVec <= kv_features && aligned8(k_in + col0) && aligned8(v_in + col0) &&
        aligned8(k_out + col0) && aligned8(v_out + col0)) {
        store_bf16x4(k_out + col0, load_bf16x4(k_in + col0));
        store_bf16x4(v_out + col0, load_bf16x4(v_in + col0));
        return;
    }
    for (uint32_t i = 0u; i < kVec; ++i) {
        const uint32_t c = col0 + i;
        if (c >= kv_features) break;
        k_out[c] = k_in[c];
        v_out[c] = v_in[c];
    }
}

}  // namespace

hipError_t launch_dflash2_kv_ring_append_bf16(
    const bf16_t* k_src,
    const bf16_t* v_src,
    bf16_t* k_ring,
    bf16_t* v_ring,
    uint32_t rows,
    uint32_t kv_features,
    uint32_t capacity,
    uint32_t position_start,
    hipStream_t stream) {
    if (k_src == nullptr || v_src == nullptr || k_ring == nullptr || v_ring == nullptr) {
        return hipErrorInvalidValue;
    }
    if (rows == 0u) {
        return hipSuccess;
    }
    if (kv_features == 0u || capacity == 0u) {
        return hipErrorInvalidValue;
    }
    if (rows > capacity) {
        const uint32_t skip = rows - capacity;
        k_src += static_cast<std::size_t>(skip) * kv_features;
        v_src += static_cast<std::size_t>(skip) * kv_features;
        position_start += skip;
        rows = capacity;
    }
    const std::size_t total = static_cast<std::size_t>(rows) * kv_features;
    const uint32_t blocks =
        static_cast<uint32_t>((total + kKvRingThreads - 1u) / kKvRingThreads);
    dflash2_kv_ring_append_kernel<<<blocks, kKvRingThreads, 0, stream>>>(
        reinterpret_cast<const bf16*>(k_src), reinterpret_cast<const bf16*>(v_src),
        reinterpret_cast<bf16*>(k_ring), reinterpret_cast<bf16*>(v_ring), rows,
        kv_features, capacity, position_start);
    return hipGetLastError();
}

hipError_t launch_dflash2_kv_ring_append_batch_bf16(
    const bf16_t* k_src,
    const bf16_t* v_src,
    const DFlash2KvRingAppendEntry* entries,
    uint32_t entry_count,
    uint32_t max_rows_per_entry,
    uint32_t kv_features,
    uint32_t capacity,
    std::size_t layer_offset,
    hipStream_t stream) {
    if (k_src == nullptr || v_src == nullptr || entries == nullptr) {
        return hipErrorInvalidValue;
    }
    if (entry_count == 0u || max_rows_per_entry == 0u) {
        return hipSuccess;
    }
    if (kv_features == 0u || capacity == 0u) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks_x =
        (kv_features + kKvRingThreads * kVec - 1u) / (kKvRingThreads * kVec);
    for (uint32_t offset = 0u; offset < entry_count; offset += kKvRingBatchChunk) {
        const uint32_t count = (entry_count - offset) < kKvRingBatchChunk
            ? (entry_count - offset) : kKvRingBatchChunk;
        KvRingAppendChunk chunk{};
        uint32_t chunk_max_rows = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            const DFlash2KvRingAppendEntry& e = entries[offset + i];
            if (e.rows != 0u && (e.k_ring == nullptr || e.v_ring == nullptr)) {
                return hipErrorInvalidValue;
            }
            chunk.k_ring[i] = reinterpret_cast<bf16*>(e.k_ring);
            chunk.v_ring[i] = reinterpret_cast<bf16*>(e.v_ring);
            if (e.rows > max_rows_per_entry) return hipErrorInvalidValue;
            const uint32_t skip = e.rows > capacity ? e.rows - capacity : 0u;
            chunk.row_begin[i] = e.row_begin + skip;
            chunk.rows[i] = e.rows - skip;
            chunk.position_start[i] = e.position_start + skip;
            if (chunk.rows[i] > chunk_max_rows) chunk_max_rows = chunk.rows[i];
        }
        if (chunk_max_rows == 0u) continue;
        dim3 grid(blocks_x, chunk_max_rows, count);
        dflash2_kv_ring_append_batch_kernel<<<grid, kKvRingThreads, 0, stream>>>(
            reinterpret_cast<const bf16*>(k_src),
            reinterpret_cast<const bf16*>(v_src),
            chunk,
            kv_features,
            capacity,
            layer_offset);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
    }
    return hipSuccess;
}

}  // namespace shelf::kernel
