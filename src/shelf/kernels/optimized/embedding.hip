#include <shelf/kernels/optimized/embedding.h>
#include <shelf/quantization/codec/e4m3_detail.h>
#include <shelf/runtime/program/device_program.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstdint>

namespace shelf::kernel {

namespace {
namespace op_embedding_bf16 {

constexpr uint32_t kThreads = kEmbeddingThreads;
static_assert(kThreads == 256u);
constexpr uint32_t kVec = 8u;

__device__ __forceinline__ void body(const EmbeddingBf16Args& args) {
    const uint32_t row = blockIdx.x;
    if (row >= args.rows) return;
    const int32_t token = args.token_ids[row];
    const uint32_t first = args.vocab_offset;
    const uint32_t last = first + args.vocab_size;
    const bool valid = token >= 0 && static_cast<uint32_t>(token) >= first &&
                       static_cast<uint32_t>(token) < last;
    bf16_t* __restrict__ dst =
        args.output + static_cast<size_t>(row) * args.output_row_stride;
    if (!valid) {
        if (args.partial_vocab != 0u) {
            for (uint32_t base = threadIdx.x * kVec; base < args.hidden_size;
                 base += static_cast<uint32_t>(blockDim.x) * kVec) {
                const uint32_t end = min(base + kVec, args.hidden_size);
                for (uint32_t i = base; i < end; ++i) dst[i] = bf16_t{};
            }
            return;
        }
        if (threadIdx.x == 0u && args.error_word != nullptr) {
            atomicCAS(args.error_word,
                      static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                      static_cast<uint32_t>(::shelf::runtime::ProgramStatus::INVALID_BINDING));
        }
        return;
    }
    const int32_t local_token = token - static_cast<int32_t>(first);
    const bf16_t* __restrict__ src =
        args.table + static_cast<size_t>(local_token) * args.hidden_size;
    for (uint32_t base = threadIdx.x * kVec; base < args.hidden_size;
         base += static_cast<uint32_t>(blockDim.x) * kVec) {
        if (base + kVec <= args.hidden_size &&
            (reinterpret_cast<uintptr_t>(src + base) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(dst + base) & 15u) == 0u) {
            const uint4 v = *reinterpret_cast<const uint4*>(src + base);
            *reinterpret_cast<uint4*>(dst + base) = v;
        } else {
            const uint32_t end = min(base + kVec, args.hidden_size);
            for (uint32_t i = base; i < end; ++i)
                dst[i] = src[i];
        }
    }
}


__device__ __forceinline__ void shard_lookup_body(
    const EmbeddingShardTable& shards,
    const int32_t* __restrict__ token_ids,
    bf16_t* __restrict__ output,
    uint32_t hidden_size,
    uint32_t output_row_stride) {
    const uint32_t row = blockIdx.x;
    const int32_t token = token_ids[row];
    bf16_t* __restrict__ dst = output + static_cast<size_t>(row) * output_row_stride;
    const bf16_t* src = nullptr;
    for (uint32_t s = 0; s < shards.count; ++s) {
        const EmbeddingShardRef& shard = shards.refs[s];
        if (token < 0) break;
        const uint32_t id = static_cast<uint32_t>(token);
        if (id >= shard.vocab_offset && id < shard.vocab_offset + shard.rows) {
            src = shard.table + static_cast<size_t>(id - shard.vocab_offset) * hidden_size;
            break;
        }
    }
    if (src == nullptr) {
        for (uint32_t base = threadIdx.x * kVec; base < hidden_size;
             base += static_cast<uint32_t>(blockDim.x) * kVec) {
            const uint32_t end = min(base + kVec, hidden_size);
            for (uint32_t i = base; i < end; ++i) dst[i] = bf16_t{};
        }
        return;
    }
    for (uint32_t base = threadIdx.x * kVec; base < hidden_size;
         base += static_cast<uint32_t>(blockDim.x) * kVec) {
        if (base + kVec <= hidden_size) {
            const uint4 v = *reinterpret_cast<const uint4*>(src + base);
            *reinterpret_cast<uint4*>(dst + base) = v;
        } else {
            const uint32_t end = min(base + kVec, hidden_size);
            for (uint32_t i = base; i < end; ++i) dst[i] = src[i];
        }
    }
}

}  // namespace op_embedding_bf16
}  // namespace

extern "C" __global__ void shelf_embedding_bf16(
    EmbeddingBf16Args args) {
    op_embedding_bf16::body(args);
}

extern "C" __global__ void shelf_embedding_shards(
    EmbeddingShardTable shards,
    const int32_t* token_ids,
    bf16_t* output,
    uint32_t hidden_size,
    uint32_t output_row_stride) {
    op_embedding_bf16::shard_lookup_body(shards, token_ids, output, hidden_size,
                                         output_row_stride);
}

hipError_t launch_embedding_bf16(
    const bf16_t* table, const int32_t* token_ids, bf16_t* output,
    uint32_t rows, uint32_t vocab_size, uint32_t hidden_size,
    uint32_t output_row_stride, uint32_t* error_word, hipStream_t stream,
    uint32_t vocab_offset, uint32_t partial_vocab) {
    if (rows == 0u) return hipSuccess;
    if (hidden_size == 0u) return hipErrorInvalidValue;
    if (table == nullptr || token_ids == nullptr || output == nullptr)
        return hipErrorInvalidValue;
    EmbeddingBf16Args args{};
    args.table = table;
    args.token_ids = token_ids;
    args.output = output;
    args.error_word = error_word;
    args.rows = rows;
    args.vocab_size = vocab_size;
    args.hidden_size = hidden_size;
    args.output_row_stride = output_row_stride;
    args.vocab_offset = vocab_offset;
    args.partial_vocab = partial_vocab;
    shelf_embedding_bf16<<<rows, op_embedding_bf16::kThreads, 0, stream>>>(
        args);
    return hipGetLastError();
}

namespace {
}  // namespace

hipError_t launch_embedding_shards_bf16(
    const EmbeddingShardTable& shards,
    const int32_t* token_ids,
    bf16_t* output,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t output_row_stride,
    hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (hidden_size == 0u || output_row_stride < hidden_size) return hipErrorInvalidValue;
    if (token_ids == nullptr || output == nullptr) return hipErrorInvalidValue;
    if (shards.count == 0u || shards.count > kEmbeddingMaxShards) return hipErrorInvalidValue;
    for (uint32_t s = 0; s < shards.count; ++s) {
        if (shards.refs[s].table == nullptr || shards.refs[s].rows == 0u)
            return hipErrorInvalidValue;
    }
    shelf_embedding_shards<<<rows, kEmbeddingThreads, 0, stream>>>(
        shards, token_ids, output, hidden_size, output_row_stride);
    return hipGetLastError();
}

namespace op_embedding_int8_w32 {

constexpr uint32_t kThreads = kEmbeddingThreads;
constexpr uint32_t kColsPerThread = 4u;
constexpr uint32_t kColsPerBlock = kThreads * kColsPerThread;

__device__ __forceinline__ uint16_t float_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return 0x7FC0u;
        return static_cast<uint16_t>(u >> 16);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ void decode_four(
    const int8_t* __restrict__ row_codes,
    const fp16_t* __restrict__ row_scales,
    uint32_t col,
    bf16_t* __restrict__ dst) {
    const float scale = static_cast<float>(row_scales[col >> 5].value);
    int8_t q0, q1, q2, q3;
    if ((reinterpret_cast<uintptr_t>(row_codes + col) & 3u) == 0u) {
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(row_codes + col);
        q0 = static_cast<int8_t>(packed & 0xFFu);
        q1 = static_cast<int8_t>((packed >> 8) & 0xFFu);
        q2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
        q3 = static_cast<int8_t>((packed >> 24) & 0xFFu);
    } else {
        q0 = row_codes[col + 0u];
        q1 = row_codes[col + 1u];
        q2 = row_codes[col + 2u];
        q3 = row_codes[col + 3u];
    }
    const uint16_t b0 = float_to_bf16_bits(static_cast<float>(q0) * scale);
    const uint16_t b1 = float_to_bf16_bits(static_cast<float>(q1) * scale);
    const uint16_t b2 = float_to_bf16_bits(static_cast<float>(q2) * scale);
    const uint16_t b3 = float_to_bf16_bits(static_cast<float>(q3) * scale);
    if ((reinterpret_cast<uintptr_t>(dst + col) & 7u) == 0u) {
        const uint64_t out64 =
            static_cast<uint64_t>(b0) |
            (static_cast<uint64_t>(b1) << 16) |
            (static_cast<uint64_t>(b2) << 32) |
            (static_cast<uint64_t>(b3) << 48);
        *reinterpret_cast<uint64_t*>(dst + col) = out64;
    } else {
        dst[col + 0u].data = b0;
        dst[col + 1u].data = b1;
        dst[col + 2u].data = b2;
        dst[col + 3u].data = b3;
    }
}

__device__ __forceinline__ void write_zero_four(
    bf16_t* __restrict__ dst,
    uint32_t col) {
    if ((reinterpret_cast<uintptr_t>(dst + col) & 7u) == 0u) {
        *reinterpret_cast<uint64_t*>(dst + col) = 0ull;
    } else {
        dst[col + 0u] = bf16_t{};
        dst[col + 1u] = bf16_t{};
        dst[col + 2u] = bf16_t{};
        dst[col + 3u] = bf16_t{};
    }
}

}  // namespace op_embedding_int8_w32

extern "C" __global__ void shelf_embedding_int8_w32(
    EmbeddingInt8W32Args args) {
    const uint32_t row = blockIdx.y;
    if (row >= args.rows) return;
    const uint32_t col = blockIdx.x * op_embedding_int8_w32::kColsPerBlock +
                         threadIdx.x * op_embedding_int8_w32::kColsPerThread;
    if (col >= args.hidden_size) return;

    const int32_t token = args.token_ids[row];
    const uint32_t first = args.vocab_offset;
    const uint32_t last = first + args.vocab_size;
    const bool valid = token >= 0 && static_cast<uint32_t>(token) >= first &&
                       static_cast<uint32_t>(token) < last;
    bf16_t* __restrict__ dst =
        args.output + static_cast<size_t>(row) * args.output_row_stride;
    if (!valid) {
        if (args.partial_vocab != 0u) {
            op_embedding_int8_w32::write_zero_four(dst, col);
            return;
        }
        if (blockIdx.x == 0u && threadIdx.x == 0u && args.error_word != nullptr) {
            atomicCAS(args.error_word,
                      static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                      static_cast<uint32_t>(::shelf::runtime::ProgramStatus::INVALID_BINDING));
        }
        return;
    }
    const size_t local_token = static_cast<size_t>(static_cast<uint32_t>(token) - first);
    const size_t blocks_per_row = static_cast<size_t>(args.hidden_size >> 5);
    const int8_t* __restrict__ row_codes =
        args.codes + local_token * args.hidden_size;
    const fp16_t* __restrict__ row_scales =
        args.scales + local_token * blocks_per_row;
    op_embedding_int8_w32::decode_four(row_codes, row_scales, col, dst);
}

extern "C" __global__ void shelf_embedding_shards_int8_w32(
    EmbeddingShardTable shards,
    const int32_t* __restrict__ token_ids,
    bf16_t* __restrict__ output,
    uint32_t hidden_size,
    uint32_t output_row_stride) {
    const uint32_t row = blockIdx.y;
    const uint32_t col = blockIdx.x * op_embedding_int8_w32::kColsPerBlock +
                         threadIdx.x * op_embedding_int8_w32::kColsPerThread;
    if (col >= hidden_size) return;

    const int32_t token = token_ids[row];
    bf16_t* __restrict__ dst = output + static_cast<size_t>(row) * output_row_stride;
    const int8_t* row_codes = nullptr;
    const fp16_t* row_scales = nullptr;
    const size_t blocks_per_row = static_cast<size_t>(hidden_size >> 5);
    if (token >= 0) {
        const uint32_t id = static_cast<uint32_t>(token);
        for (uint32_t s = 0; s < shards.count; ++s) {
            const EmbeddingShardRef& shard = shards.refs[s];
            if (id >= shard.vocab_offset && id < shard.vocab_offset + shard.rows) {
                const size_t local_token = static_cast<size_t>(id - shard.vocab_offset);
                row_codes = shard.int8_codes + local_token * hidden_size;
                row_scales = shard.int8_scales + local_token * blocks_per_row;
                break;
            }
        }
    }
    if (row_codes == nullptr) {
        op_embedding_int8_w32::write_zero_four(dst, col);
        return;
    }
    op_embedding_int8_w32::decode_four(row_codes, row_scales, col, dst);
}

hipError_t launch_embedding_int8_w32(
    const int8_t* codes,
    const fp16_t* scales,
    const int32_t* token_ids,
    bf16_t* output,
    uint32_t rows,
    uint32_t vocab_size,
    uint32_t hidden_size,
    uint32_t output_row_stride,
    uint32_t* error_word,
    hipStream_t stream,
    uint32_t vocab_offset,
    uint32_t partial_vocab) {
    if (rows == 0u) return hipSuccess;
    if (hidden_size == 0u || (hidden_size & 31u) != 0u || output_row_stride < hidden_size)
        return hipErrorInvalidValue;
    if (codes == nullptr || scales == nullptr || token_ids == nullptr || output == nullptr)
        return hipErrorInvalidValue;
    EmbeddingInt8W32Args args{};
    args.codes = codes;
    args.scales = scales;
    args.token_ids = token_ids;
    args.output = output;
    args.error_word = error_word;
    args.rows = rows;
    args.vocab_size = vocab_size;
    args.hidden_size = hidden_size;
    args.output_row_stride = output_row_stride;
    args.vocab_offset = vocab_offset;
    args.partial_vocab = partial_vocab;
    const uint32_t col_blocks =
        (hidden_size + op_embedding_int8_w32::kColsPerBlock - 1u) /
        op_embedding_int8_w32::kColsPerBlock;
    shelf_embedding_int8_w32<<<dim3(col_blocks, rows), kEmbeddingThreads, 0, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_embedding_shards_int8_w32(
    const EmbeddingShardTable& shards,
    const int32_t* token_ids,
    bf16_t* output,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t output_row_stride,
    hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (hidden_size == 0u || (hidden_size & 31u) != 0u || output_row_stride < hidden_size)
        return hipErrorInvalidValue;
    if (token_ids == nullptr || output == nullptr) return hipErrorInvalidValue;
    if (shards.count == 0u || shards.count > kEmbeddingMaxShards) return hipErrorInvalidValue;
    for (uint32_t s = 0; s < shards.count; ++s) {
        if (shards.refs[s].int8_codes == nullptr || shards.refs[s].int8_scales == nullptr ||
            shards.refs[s].rows == 0u) {
            return hipErrorInvalidValue;
        }
    }
    const uint32_t col_blocks =
        (hidden_size + op_embedding_int8_w32::kColsPerBlock - 1u) /
        op_embedding_int8_w32::kColsPerBlock;
    shelf_embedding_shards_int8_w32<<<dim3(col_blocks, rows), kEmbeddingThreads, 0, stream>>>(
        shards, token_ids, output, hidden_size, output_row_stride);
    return hipGetLastError();
}

extern "C" __global__ void shelf_embedding_scatter_bf16(
    const bf16_t* __restrict__ mm_embeds,
    const uint32_t* __restrict__ mm_embed_rows,
    bf16_t* __restrict__ output,
    uint32_t mm_embed_count,
    uint32_t max_rows,
    uint32_t hidden_size,
    uint32_t output_row_stride) {
    const uint32_t i = blockIdx.x;
    if (i >= mm_embed_count) return;
    const uint32_t dst_row = mm_embed_rows[i];
    if (dst_row >= max_rows) return;
    const bf16_t* __restrict__ src = mm_embeds + static_cast<size_t>(i) * hidden_size;
    bf16_t* __restrict__ dst = output + static_cast<size_t>(dst_row) * output_row_stride;
    for (uint32_t col = threadIdx.x; col < hidden_size; col += blockDim.x) {
        dst[col] = src[col];
    }
}

hipError_t launch_embedding_scatter_bf16(
    const bf16_t* mm_embeds,
    const uint32_t* mm_embed_rows,
    bf16_t* output,
    uint32_t mm_embed_count,
    uint32_t max_rows,
    uint32_t hidden_size,
    uint32_t output_row_stride,
    hipStream_t stream) {
    if (mm_embed_count == 0u) return hipSuccess;
    if (mm_embeds == nullptr || mm_embed_rows == nullptr || output == nullptr)
        return hipErrorInvalidValue;
    if (hidden_size == 0u || output_row_stride < hidden_size || max_rows == 0u)
        return hipErrorInvalidValue;
    shelf_embedding_scatter_bf16<<<dim3(mm_embed_count), kEmbeddingThreads, 0, stream>>>(
        mm_embeds, mm_embed_rows, output, mm_embed_count, max_rows, hidden_size,
        output_row_stride);
    return hipGetLastError();
}

}  // namespace shelf::kernel
