#pragma once

#include <shelf/core/memory/types.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

inline constexpr const char* kEmbeddingBf16Symbol =
    "shelf_embedding_bf16";
inline constexpr const char* kEmbeddingInt8W32Symbol =
    "shelf_embedding_int8_w32";

inline constexpr uint32_t kEmbeddingThreads = 256u;

struct EmbeddingBf16Args {
    const bf16_t* table = nullptr;
    const int32_t* token_ids = nullptr;
    bf16_t* output = nullptr;
    uint32_t* error_word = nullptr;
    uint32_t rows = 0;
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t output_row_stride = 0;
    uint32_t vocab_offset = 0;
    uint32_t partial_vocab = 0;
};

struct EmbeddingInt8W32Args {
    const int8_t* codes = nullptr;
    const fp16_t* scales = nullptr;
    const int32_t* token_ids = nullptr;
    bf16_t* output = nullptr;
    uint32_t* error_word = nullptr;
    uint32_t rows = 0;
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t output_row_stride = 0;
    uint32_t vocab_offset = 0;
    uint32_t partial_vocab = 0;
};

static_assert(sizeof(EmbeddingInt8W32Args) == 64);
static_assert(alignof(EmbeddingInt8W32Args) == 8);

static_assert(sizeof(EmbeddingBf16Args) == 56);
static_assert(alignof(EmbeddingBf16Args) == 8);
static_assert(offsetof(EmbeddingBf16Args, table) == 0);
static_assert(offsetof(EmbeddingBf16Args, token_ids) == 8);
static_assert(offsetof(EmbeddingBf16Args, output) == 16);
static_assert(offsetof(EmbeddingBf16Args, error_word) == 24);
static_assert(offsetof(EmbeddingBf16Args, rows) == 32);
static_assert(offsetof(EmbeddingBf16Args, vocab_size) == 36);
static_assert(offsetof(EmbeddingBf16Args, hidden_size) == 40);
static_assert(offsetof(EmbeddingBf16Args, output_row_stride) == 44);
static_assert(offsetof(EmbeddingBf16Args, vocab_offset) == 48);
static_assert(offsetof(EmbeddingBf16Args, partial_vocab) == 52);

hipError_t launch_embedding_bf16(
    const bf16_t* table,
    const int32_t* token_ids,
    bf16_t* output,
    uint32_t rows,
    uint32_t vocab_size,
    uint32_t hidden_size,
    uint32_t output_row_stride,
    uint32_t* error_word,
    hipStream_t stream,
    uint32_t vocab_offset = 0u,
    uint32_t partial_vocab = 0u);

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
    uint32_t vocab_offset = 0u,
    uint32_t partial_vocab = 0u);

struct EmbeddingShardRef {
    const bf16_t* table = nullptr;
    const int8_t* int8_codes = nullptr;
    const fp16_t* int8_scales = nullptr;
    uint32_t vocab_offset = 0;
    uint32_t rows = 0;
};

inline constexpr uint32_t kEmbeddingMaxShards = 4u;

struct EmbeddingShardTable {
    EmbeddingShardRef refs[kEmbeddingMaxShards];
    uint32_t count = 0;
};

hipError_t launch_embedding_shards_bf16(
    const EmbeddingShardTable& shards,
    const int32_t* token_ids,
    bf16_t* output,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t output_row_stride,
    hipStream_t stream);

hipError_t launch_embedding_shards_int8_w32(
    const EmbeddingShardTable& shards,
    const int32_t* token_ids,
    bf16_t* output,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t output_row_stride,
    hipStream_t stream);

hipError_t launch_embedding_scatter_bf16(
    const bf16_t* mm_embeds,
    const uint32_t* mm_embed_rows,
    bf16_t* output,
    uint32_t mm_embed_count,
    uint32_t max_rows,
    uint32_t hidden_size,
    uint32_t output_row_stride,
    hipStream_t stream);

}  // namespace shelf::kernel
