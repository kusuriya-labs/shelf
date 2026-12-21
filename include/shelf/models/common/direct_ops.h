#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/engine/model_runner.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/types/device_batch_context.h>
#include <shelf/weights/matrix_weight.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shelf::models {

template <typename T>
Result<gpu::Tensor> direct_alloc_1d(gpu::GpuArena& arena, std::size_t count,
                                    std::size_t alignment = 256u) {
    const std::size_t bytes = (count == 0u ? 1u : count) * sizeof(T);
    auto alloc = arena.allocate_aligned(bytes, alignment);
    if (!alloc.ok()) {
        return alloc.status();
    }
    return gpu::Tensor::create<T>(alloc.value(), {count == 0u ? 1u : count}, {1u});
}

struct DirectLinearWorkspace {
    gpu::Tensor act_codes;
    gpu::Tensor act_scales;
    gpu::Tensor exl3_accum;
    gpu::Tensor attn_partials;
    gpu::Tensor error_word;
    gpu::Tensor sampled_tokens;

    uint32_t max_rows = 0u;
    uint32_t max_k = 0u;
    uint32_t max_n = 0u;

    Status init(gpu::GpuArena& arena, uint32_t max_rows_cap, uint32_t max_k_cap,
                uint32_t max_n_cap, std::size_t extra_accum_bytes = 0u,
                std::size_t attn_partial_bytes = 0u);
    void reset() noexcept;
};

struct DirectSlotTable {
    uint32_t max_seqs = 0u;
    uint32_t max_seq_len = 0u;
    uint32_t max_batch_tokens = 0u;
    uint32_t page_tokens = 16u;
    uint32_t block_table_stride = 0u;

    std::vector<std::vector<state::PageId>> slot_pages;
    std::vector<uint32_t> host_block_tables;
    std::vector<uint32_t> host_row_slots;
    std::vector<uint32_t> host_row_positions;
    std::vector<int32_t> host_token_ids;
    std::vector<uint32_t> host_output_rows;
    std::vector<uint64_t> host_draw_indices;
    std::vector<runtime::DeviceSamplingParams> host_sampling;
    std::vector<runtime::DeviceRequestDescriptor> host_requests;
    uint32_t last_max_request_rows = 0u;
    runtime::DeviceBatchContext host_batch_ctx{};

    gpu::Tensor dev_block_tables;
    gpu::Tensor dev_row_slots;
    gpu::Tensor dev_row_positions;
    gpu::Tensor dev_token_ids;
    gpu::Tensor dev_output_rows;
    gpu::Tensor dev_sampling;
    gpu::Tensor dev_requests;
    gpu::Tensor dev_batch_ctx;

    Status init(gpu::GpuArena& arena, uint32_t max_seqs_cap, uint32_t max_seq_len_cap,
                uint32_t max_batch_tokens_cap, uint32_t page_tokens_val);
    Status prepare_batch(const engine::StepBatch& batch, state::PagedKVPool& kv_pool,
                         hipStream_t stream);
    Status commit_or_rollback(const engine::CommitPlan& plan, state::PagedKVPool& kv_pool);
    void release_all(state::PagedKVPool& kv_pool) noexcept;
    void reset() noexcept;

    state::SequenceBlockTableDeviceView block_table_view() const noexcept;
    const runtime::DeviceBatchContext* device_batch_ctx() const noexcept;
};

Status direct_init_rope_table_default(double* inv_freq_device, uint32_t head_dim,
                                      double theta, bool f32_freq, hipStream_t stream);

Status direct_init_rope_table_yarn(double* inv_freq_device, uint32_t head_dim,
                                   double theta, double factor,
                                   uint32_t original_max_pos, double beta_fast,
                                   double beta_slow, bool truncate, bool f32_freq,
                                   hipStream_t stream);

Status direct_embedding(const weights::MatrixWeight& embed, const int32_t* token_ids,
                        bf16_t* output, uint32_t rows, uint32_t hidden_size,
                        uint32_t output_row_stride, uint32_t* error_word,
                        hipStream_t stream);

Status direct_linear(const weights::MatrixWeight& weight, const bf16_t* input,
                     void* output, bool output_f32, uint32_t rows,
                     uint32_t input_row_stride, uint32_t output_row_stride,
                     DirectLinearWorkspace& ws, hipStream_t stream);

Status direct_kv_append(const state::PagedKVPool& kv_pool, uint32_t layer,
                        const bf16_t* k, uint32_t k_stride, const bf16_t* v,
                        uint32_t v_stride, const DirectSlotTable& slots, uint32_t rows,
                        hipStream_t stream);

Status direct_paged_attention(const state::PagedKVPool& kv_pool, uint32_t layer,
                              const bf16_t* q, uint32_t q_stride, void* output,
                              uint32_t out_stride, bool output_f32, uint32_t q_heads,
                              float scale, uint32_t sliding_window,
                              const DirectSlotTable& slots, uint32_t rows,
                              bool is_decode_only, DirectLinearWorkspace& ws,
                              hipStream_t stream,
                              const uint8_t* block_mask = nullptr,
                              uint32_t mask_stride = 0u,
                              uint32_t mask_blocks = 0u,
                              uint32_t mask_block_shift = 0u);

Status direct_select_tokens(const float* logits_device, uint32_t num_outputs,
                            uint32_t vocab_size, uint32_t logits_row_stride,
                            const engine::StepBatch& batch, const DirectSlotTable& slots,
                            DirectLinearWorkspace& ws, engine::StepOutput& output,
                            hipStream_t stream);

kernel::KVCacheDType parse_kv_cache_dtype(const std::string& name);

Result<std::unique_ptr<state::PagedKVPool>> direct_create_kv_pool(
    gpu::GpuArena& arena, uint32_t num_pages, uint32_t page_tokens,
    uint32_t num_attention_layers, uint32_t kv_heads, uint32_t head_dim,
    kernel::KVCacheDType dtype);

}
