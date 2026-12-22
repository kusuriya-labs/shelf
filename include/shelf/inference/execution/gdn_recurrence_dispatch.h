#pragma once
#include <shelf/core/status.h>
#include <shelf/runtime/execution/weight_table.h>
#include <shelf/kernels/arch/gdn/recurrence.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace shelf::execution {

struct HostExecutionContext;

struct GdnRecurrenceResolvedArgs {
    ::shelf::kernel::GdnRecurrenceArgs kernel;
    uint32_t rows = 0;
    uint32_t num_requests = 0;
    uint32_t max_request_rows = 0;
};

Status direct_gdn_recurrence(
    uint32_t state_index,
    const float* q,
    uint32_t q_row_stride,
    const float* k,
    uint32_t k_row_stride,
    const ::shelf::bf16_t* v,
    uint32_t v_row_stride,
    const ::shelf::bf16_t* a,
    uint32_t a_row_stride,
    const ::shelf::bf16_t* b,
    uint32_t b_row_stride,
    const ::shelf::bf16_t* dt_bias,
    const ::shelf::bf16_t* a_log,
    uint32_t key_heads,
    float* output,
    uint32_t output_row_stride,
    HostExecutionContext& ctx,
    hipStream_t stream);

}
