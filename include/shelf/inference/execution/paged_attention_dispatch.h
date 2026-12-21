#pragma once
#include <shelf/core/status.h>
#include <shelf/runtime/program/program.h>
#include <shelf/kernels/fused/attention/rotg4.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace shelf::execution {

struct HostExecutionContext;

struct PagedAttentionResolvedArgs {
    ::shelf::kernel::KVCacheDType kv_dtype = ::shelf::kernel::KVCacheDType::BF16;
    ::shelf::runtime::ValueDType output_dtype = ::shelf::runtime::ValueDType::BF16;
    ::shelf::kernel::PagedAttentionCommonArgs common;
    const bf16_t* k_bf16_pool = nullptr;
    const bf16_t* v_bf16_pool = nullptr;
    const ::shelf::kernel::fp8e4m3_storage_t* k_fp8_pool = nullptr;
    const ::shelf::kernel::fp8e4m3_storage_t* v_fp8_pool = nullptr;
    const float* k_scale_pool = nullptr;
    const float* v_scale_pool = nullptr;
    const uint8_t* k_rotg4_pool = nullptr;
    const uint8_t* v_rotg4_pool = nullptr;
    const uint8_t* k_rotg4_host_pool = nullptr;
    const uint8_t* v_rotg4_host_pool = nullptr;
    uint32_t rotg4_vram_num_pages = 0u;
    uint32_t rotg4_host_num_pages = 0u;
    const uint16_t* k_rotg4_sink_pool = nullptr;
    const uint16_t* v_rotg4_sink_pool = nullptr;
    const uint32_t* rotg4_page_sink_ids = nullptr;
    uint32_t rotg4_sink_slots = 0u;
    uint32_t rotg4_sink_slot_tokens = 0u;
    ::shelf::kernel::RotG4KVCacheFormat rotg4_format{};
    uint32_t rotg4_source_layer = 0u;
    // Block budget of the QSA select that produced block_mask (0 when the mask has no
    // QSA producer). A batch whose visible blocks fit the budget selects every block, so
    // the dense attention path is used instead of the masked one.
    uint32_t qsa_top_k = 0u;
    bool mask_covers_visible = true;
};

struct DirectPagedAttentionRequest {
    uint32_t layer = 0u;
    const bf16_t* q = nullptr;
    uint32_t q_row_stride = 0u;
    void* output = nullptr;
    ::shelf::runtime::ValueDType output_dtype = ::shelf::runtime::ValueDType::BF16;
    uint32_t output_row_stride = 0u;
    uint32_t q_features = 0u;
    uint32_t head_dim = 0u;
    float scale = 0.0f;
    uint32_t sliding_window = 0u;
    const uint8_t* block_mask = nullptr;
    uint32_t mask_row_stride = 0u;
    uint32_t mask_feature_bytes = 0u;
    uint32_t mask_block_size = 0u;
    uint32_t qsa_top_k = 0u;
};

Result<PagedAttentionResolvedArgs>
resolve_paged_attention_args_direct(
    const DirectPagedAttentionRequest& req,
    const HostExecutionContext& ctx);

Result<uint32_t> direct_paged_attention_plan_signature(
    const DirectPagedAttentionRequest& req,
    const HostExecutionContext& ctx,
    bool use_prefill);

Status direct_paged_attention(
    const DirectPagedAttentionRequest& req,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<PagedAttentionResolvedArgs>
resolve_paged_attention_args(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    const HostExecutionContext& ctx);

struct PagedAttentionPlan {
    bool optimized = false;
    bool use_prefill = false;
    bool qsa_sparse = false;
    bool verify_tile = false;
    bool mask_all_visible = false;
    uint32_t splits = 1u;
    uint32_t prefill_kv_blocks = 0u;
};

constexpr uint32_t kPagedAttentionPrefillMinRows = 128u;
constexpr uint32_t kPagedAttentionSplitMinVisible = 2048u;

uint32_t make_paged_attention_plan_key(const PagedAttentionPlan& plan);

PagedAttentionPlan plan_paged_attention(
    const PagedAttentionResolvedArgs& args,
    const HostExecutionContext& ctx,
    bool use_prefill);

Result<uint32_t> paged_attention_plan_signature(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    HostExecutionContext& ctx,
    bool use_prefill);

Result<OptimizedLaunchResult>
try_launch_paged_attention(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    HostExecutionContext& ctx,
    hipStream_t stream);

}  // namespace shelf::execution
