#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

inline constexpr uint32_t kQsaSparseHeadDim = 256u;
inline constexpr uint32_t kQsaSparseBlockTokens = 4u;
inline constexpr uint32_t kQsaSparseQPerKv = 6u;
inline constexpr uint32_t kQsaSparseQPerKvOct = 8u;
inline constexpr uint32_t kQsaSparseQPerKvWide = 12u;
inline constexpr uint32_t kQsaSparseWmmaPrefillMinRows = 64u;
inline constexpr uint32_t kQsaUnion8TileRows = 8u;
inline constexpr uint32_t kQsaUnion8MaxBlocks = 2048u;
inline constexpr uint32_t kQsaUnion8MinRows = 16u;

struct QsaSparseDenseBlocks {
    const int32_t* blocks = nullptr;
    const uint32_t* counts = nullptr;
    uint32_t row_stride = 0u;
    void* union_scratch = nullptr;
    uint64_t union_scratch_bytes = 0u;
    void* q_rot_scratch = nullptr;
    uint64_t q_rot_scratch_bytes = 0u;
    const uint8_t* k_host_pool = nullptr;
    const uint8_t* v_host_pool = nullptr;
    uint32_t vram_num_pages = 0u;
    uint32_t host_num_pages = 0u;
};

uint64_t qsa_sparse_union8_scratch_bytes(uint32_t rows, uint32_t kv_heads = 8u);

uint64_t qsa_sparse_union8_q_rot_bytes(uint32_t rows, uint32_t q_heads);

uint64_t qsa_sparse_partial_bytes(uint32_t rows, uint32_t kv_heads, uint32_t splits,
                                  uint32_t q_per_kv = kQsaSparseQPerKv);

uint32_t qsa_sparse_splits(uint32_t rows, uint32_t kv_heads, uint64_t workspace_bytes,
                           uint32_t q_per_kv = kQsaSparseQPerKv);

hipError_t launch_qsa_sparse_attention(const PagedAttentionCommonArgs& common,
                                       const bf16_t* k_pool, const bf16_t* v_pool,
                                       float* partials, uint32_t splits,
                                       hipStream_t stream,
                                       uint32_t q_per_kv = kQsaSparseQPerKv,
                                       QsaSparseDenseBlocks dense = {});

hipError_t launch_qsa_sparse_attention_fp8(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const float* k_scales, const float* v_scales,
    float* partials, uint32_t splits, hipStream_t stream,
    uint32_t q_per_kv = kQsaSparseQPerKv,
    QsaSparseDenseBlocks dense = {});

hipError_t launch_qsa_sparse_attention_rotg4(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const uint16_t* k_sink_pool, const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids, uint32_t sink_slots,
    uint32_t sink_slot_tokens, RotG4KVCacheFormat format,
    float* partials, uint32_t splits, hipStream_t stream,
    uint32_t q_per_kv = kQsaSparseQPerKv,
    QsaSparseDenseBlocks dense = {});

hipError_t launch_qsa_sparse_prefill_wmma_bf16(
    const PagedAttentionCommonArgs& common,
    const bf16_t* k_pool, const bf16_t* v_pool,
    hipStream_t stream, uint32_t q_per_kv = kQsaSparseQPerKv,
    QsaSparseDenseBlocks dense = {});

hipError_t launch_qsa_sparse_prefill_wmma_fp8(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const float* k_scales, const float* v_scales,
    hipStream_t stream, uint32_t q_per_kv = kQsaSparseQPerKv,
    QsaSparseDenseBlocks dense = {});

hipError_t launch_qsa_sparse_prefill_wmma_rotg4(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const uint16_t* k_sink_pool, const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids, uint32_t sink_slots,
    uint32_t sink_slot_tokens, RotG4KVCacheFormat format,
    hipStream_t stream, uint32_t q_per_kv = kQsaSparseQPerKv,
    QsaSparseDenseBlocks dense = {});

hipError_t launch_qsa_sparse_reduce(const PagedAttentionCommonArgs& common,
                                    const float* partials, uint32_t splits,
                                    hipStream_t stream,
                                    uint32_t q_per_kv = kQsaSparseQPerKv);

}  // namespace shelf::kernel
