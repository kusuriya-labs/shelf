#pragma once

#include <shelf/kernels/kv_types.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shelf::kernel {

struct SrKvAttentionDeviceView {
    const uint8_t* k_pool = nullptr;
    const uint8_t* v_pool = nullptr;
    const uint16_t* k_sink_pool = nullptr;
    const uint16_t* v_sink_pool = nullptr;
    const uint32_t* page_sink_ids = nullptr;
    const float* stats_pool = nullptr;
    const uint32_t* stats_state = nullptr;
    uint32_t sink_slots = 0u;
    uint32_t sink_slot_tokens = 0u;
    SrKVCacheFormat format{};
};

hipError_t launch_attention_paged_sr_kv_split(
    const PagedAttentionCommonArgs& common,
    const SrKvAttentionDeviceView& view,
    float* partials,
    uint32_t splits,
    hipStream_t stream);

hipError_t launch_attention_paged_sr_kv_reduce(
    const PagedAttentionCommonArgs& common,
    const SrKvAttentionDeviceView& view,
    const float* partials,
    uint32_t splits,
    hipStream_t stream);

inline constexpr uint32_t kSrKvPrefillKvBlockTokens = 2048u;

constexpr uint64_t sr_kv_prefill_splitkv_scratch_bytes(
    uint32_t rows,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t block_tokens = kSrKvPrefillKvBlockTokens) noexcept {
    const auto align256 = [](uint64_t x) noexcept -> uint64_t {
        return (x + 255ull) & ~255ull;
    };
    const uint64_t k_bytes =
        align256(static_cast<uint64_t>(kv_heads) * block_tokens * head_dim);
    const uint64_t v_bytes =
        align256(static_cast<uint64_t>(kv_heads) * block_tokens * head_dim * 2ull);
    const uint64_t ks_bytes =
        align256(static_cast<uint64_t>(kv_heads) * block_tokens * sizeof(float));
    const uint64_t state_bytes =
        align256(static_cast<uint64_t>(rows) * q_heads * sizeof(float));
    return k_bytes + v_bytes + ks_bytes + state_bytes * 2ull;
}

hipError_t launch_attention_paged_sr_kv_prefill(
    const PagedAttentionCommonArgs& common,
    const SrKvAttentionDeviceView& view,
    hipStream_t stream);

hipError_t launch_attention_paged_sr_kv_prefill_splitkv(
    const PagedAttentionCommonArgs& common,
    const SrKvAttentionDeviceView& view,
    void* scratch,
    uint64_t scratch_bytes,
    uint32_t max_visible_tokens,
    uint32_t min_visible_tokens,
    hipStream_t stream);

hipError_t launch_sr_kv_qk_parity_probe(
    const int8_t* q_i8,
    const int32_t* q_row_sum,
    const uint8_t* k_plane_page,
    int32_t* out_dots_16x16,
    uint32_t head_dim,
    uint32_t k_bits,
    SrKVSeedMode seed_mode,
    hipStream_t stream);

hipError_t launch_sr_kv_pv_parity_probe(
    const _Float16* p_f16_16x16,
    const uint8_t* v_plane_page,
    float* out_16xd,
    uint32_t head_dim,
    uint32_t v_bits,
    SrKVSeedMode seed_mode,
    hipStream_t stream);

}
