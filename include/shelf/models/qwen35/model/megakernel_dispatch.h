#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/weights/model_weights.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::qwen35 {

bool qwen35_dense_megakernel_capable(const Qwen35TextConfig& config,
                                     const Qwen35ModelWeights& weights) noexcept;

bool qwen35_dense_megakernel_eligible(const execution::HostExecutionContext& ctx);

uint64_t qwen35_dense_megakernel_program_fingerprint(
    const execution::HostExecutionContext& ctx) noexcept;

bool qwen35_dense_megakernel_graph_compatible(
    const execution::HostExecutionContext& ctx,
    uint64_t program_fingerprint);

Result<bool> try_qwen35_dense_megakernel_single(
    execution::HostExecutionContext& ctx,
    hipStream_t stream);

Status destroy_qwen35_dense_megakernel_cache_opaque(void* cache) noexcept;

uint32_t qwen35_dense_verify_batch_row_budget(uint32_t kv_dtype) noexcept;

}
