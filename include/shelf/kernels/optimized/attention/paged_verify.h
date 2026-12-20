#pragma once
#include <shelf/kernels/optimized/attention/paged_attention.h>

namespace shelf::kernel {

inline constexpr uint32_t kPagedVerifySplits = 64u;
inline constexpr uint32_t kPagedVerifyPartialFloats = 258u;

inline bool paged_verify_geometry(const PagedAttentionCommonArgs& a) {
    const bool heads_ok = (a.q_heads == 24u && (a.kv_heads == 4u || a.kv_heads == 2u)) ||
                          ((a.q_heads == 12u || a.q_heads == 6u) && a.kv_heads == 1u);
    return a.rows >= 2u && a.rows <= 16u && heads_ok &&
           a.head_dim == 256u && a.page_tokens == 16u && a.output_dtype == PagedAttentionOutputDType::F32 &&
           a.tree_anc_offsets == nullptr && a.tree_anc_positions == nullptr && a.block_mask == nullptr &&
           a.sliding_window == 0u;
}

inline uint64_t paged_verify_workspace_bytes(uint32_t rows, uint32_t heads, uint32_t splits,
                                             KVCacheDType dtype) {
    const uint64_t jobs = uint64_t(rows) * heads;
    return jobs * splits * kPagedVerifyPartialFloats * sizeof(float) +
           (dtype == KVCacheDType::ROTG4 ? jobs * 256u * sizeof(uint16_t) : 0u);
}

struct PagedVerifyCache {
    const void* k = nullptr;
    const void* v = nullptr;
    const float* k_scale = nullptr;
    const float* v_scale = nullptr;
    const uint16_t* k_sink = nullptr;
    const uint16_t* v_sink = nullptr;
    const uint32_t* page_sink_ids = nullptr;
    uint32_t sink_slots = 0;
    uint32_t sink_slot_tokens = 0;
    RotG4KVCacheFormat format{};
    const uint8_t* k_host = nullptr;
    const uint8_t* v_host = nullptr;
    uint32_t vram_pages = 0u;
    uint32_t host_pages = 0u;
};

hipError_t launch_paged_verify_split(const PagedAttentionCommonArgs& args, KVCacheDType dtype,
                                     PagedVerifyCache cache, float* partials, uint32_t splits,
                                     hipStream_t stream);

hipError_t launch_paged_verify_reduce(const PagedAttentionCommonArgs& args, KVCacheDType dtype,
                                      const float* partials, uint32_t splits, hipStream_t stream);

}
