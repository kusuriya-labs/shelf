#pragma once

#include <cstddef>
#include <cstdint>

namespace shelf::runtime {

inline constexpr std::uint32_t kQsaSparsePrefillMinTokens = 4097u;
inline constexpr std::uint32_t kQsaSparseBlockTokens = 4u;
inline constexpr std::uint32_t kQsaSparseHeadDim = 256u;
inline constexpr std::uint32_t kQsaSelectHeadDim = 128u;
inline constexpr std::uint32_t kQsaSelectTiledHeads = 4u;
inline constexpr std::uint32_t kQsaSelectChunkBlocks = 64u;
inline constexpr std::uint32_t kQsaSelectMaxTopK = 1024u;
inline constexpr std::uint32_t kQsaScoreRowTileMax = 2048u;
inline constexpr std::uint32_t kQsaFullBitmaskMaxRows = 128u;

inline constexpr std::uint64_t kQsaTopkWorkspaceBytes =
    static_cast<std::uint64_t>(kQsaScoreRowTileMax) * 2u * kQsaSelectMaxTopK *
    (sizeof(float) + sizeof(std::int32_t));

inline constexpr std::uint32_t qsa_mask_bytes_for_blocks(std::uint32_t blocks) noexcept {
    if (blocks == 0u) return 0u;
    const std::uint64_t words = (static_cast<std::uint64_t>(blocks) + 31u) / 32u;
    return static_cast<std::uint32_t>(words * 4u);
}

inline constexpr std::uint32_t qsa_short_bitmask_blocks(
    std::uint32_t compress_ratio, std::uint32_t top_k) noexcept {
    if (compress_ratio == 0u) return 0u;
    const std::uint32_t prefill_blocks =
        ((kQsaSparsePrefillMinTokens - 1u) / compress_ratio) + 1u;
    const std::uint32_t budget_blocks = top_k + 1u;
    return prefill_blocks > budget_blocks ? prefill_blocks : budget_blocks;
}

inline constexpr std::uint32_t qsa_workspace_mask_bytes(
    std::uint32_t blocks,
    std::uint32_t compress_ratio,
    std::uint32_t top_k,
    std::uint32_t rows) noexcept {
    const std::uint32_t full_bytes = qsa_mask_bytes_for_blocks(blocks);
    if (rows <= kQsaFullBitmaskMaxRows || compress_ratio == 0u) {
        return full_bytes;
    }
    const std::uint32_t cap_bytes =
        qsa_mask_bytes_for_blocks(qsa_short_bitmask_blocks(compress_ratio, top_k));
    return full_bytes < cap_bytes ? full_bytes : cap_bytes;
}

inline constexpr bool qsa_sparse_q_per_kv_supported(
    std::uint32_t q_heads, std::uint32_t kv_heads) noexcept {
    if (kv_heads == 0u || (q_heads % kv_heads) != 0u) return false;
    const std::uint32_t ratio = q_heads / kv_heads;
    return ratio == 6u || ratio == 8u || ratio == 12u;
}

inline constexpr std::uint32_t qsa_dense_row_stride(std::uint32_t top_k) noexcept {
    return (top_k + 1u + 3u) & ~3u;
}

inline constexpr std::uint64_t qsa_dense_table_bytes(
    std::uint32_t rows, std::uint32_t top_k) noexcept {
    const std::uint64_t counts_bytes =
        (static_cast<std::uint64_t>(rows) * sizeof(std::uint32_t) + 255ull) & ~255ull;
    const std::uint64_t blocks_bytes =
        static_cast<std::uint64_t>(rows) * qsa_dense_row_stride(top_k) * sizeof(std::int32_t);
    return counts_bytes + blocks_bytes;
}

inline constexpr std::uint32_t qsa_multi_window_dense_row_tile(
    std::uint32_t rows,
    std::uint32_t top_k,
    std::uint64_t topk_workspace_bytes) noexcept {
    if (rows == 0u || top_k == 0u || top_k > kQsaSelectMaxTopK) return 0u;
    const std::uint64_t dense_aligned = (qsa_dense_table_bytes(rows, top_k) + 255ull) & ~255ull;
    if (dense_aligned + 512ull >= topk_workspace_bytes) return 0u;
    std::uint32_t half = kQsaSelectChunkBlocks;
    while (half < top_k) half <<= 1u;
    const std::uint64_t count = static_cast<std::uint64_t>(half) * 2u;
    const std::uint64_t avail = topk_workspace_bytes - dense_aligned;
    const std::uint64_t per_row = count * (sizeof(float) + sizeof(std::int32_t));
    if (avail <= 256ull || per_row == 0u) return 0u;
    std::uint64_t max_rows = (avail - 256ull) / per_row;
    if (max_rows > kQsaScoreRowTileMax) max_rows = kQsaScoreRowTileMax;
    if (max_rows > rows) max_rows = rows;
    if (max_rows < rows && max_rows >= 16u) max_rows &= ~15ull;
    if (max_rows == 0u) return 0u;
    const std::uint64_t score_bytes = (max_rows * count * sizeof(float) + 255ull) & ~255ull;
    const std::uint64_t index_bytes = max_rows * count * sizeof(std::int32_t);
    if (dense_aligned + score_bytes + index_bytes > topk_workspace_bytes) return 0u;
    return static_cast<std::uint32_t>(max_rows);
}

inline constexpr bool qsa_dense_workspace_fits(
    std::uint32_t rows,
    std::uint32_t top_k,
    std::uint64_t topk_workspace_bytes = kQsaTopkWorkspaceBytes) noexcept {
    return qsa_multi_window_dense_row_tile(rows, top_k, topk_workspace_bytes) != 0u;
}

}
