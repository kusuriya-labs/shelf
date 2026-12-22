#pragma once
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/runtime/execution/weight_table.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace shelf::kernel { struct Exl3SwigluProducer; struct Exl3GdnProducer; struct Exl3AttnProducer; }
namespace shelf::execution {


struct HostExecutionContext;
struct HostResolvedValue;
struct BoundaryDeferred;
struct FinalProducer;

enum class KernelMode : uint8_t {
    Correctness,
    Auto,
};

KernelMode current_kernel_mode() noexcept;
Result<KernelMode> read_kernel_mode();

class ScopedKernelModeOverride {
public:
    explicit ScopedKernelModeOverride(KernelMode mode) noexcept;
    ~ScopedKernelModeOverride() noexcept;
    ScopedKernelModeOverride(const ScopedKernelModeOverride&) = delete;
    ScopedKernelModeOverride& operator=(const ScopedKernelModeOverride&) = delete;

private:
    bool had_previous_ = false;
    KernelMode previous_ = KernelMode::Auto;
};

enum class OptimizedLaunchKind : uint8_t {
    NotApplicable,
    Launched,
    Skipped,
};

struct OptimizedLaunchResult {
    OptimizedLaunchKind kind = OptimizedLaunchKind::NotApplicable;
    uint32_t dispatch_count = 1;
};
Result<OptimizedLaunchResult> launch_linear_exl3_mul24_resolved(
    const ::shelf::runtime::WeightSlot& e,
    const HostResolvedValue& in,
    const HostResolvedValue& dst,
    uint32_t rows,
    bool out_bf16,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const ::shelf::kernel::Exl3SwigluProducer* producer = nullptr,
    const ::shelf::kernel::Exl3GdnProducer* gdn_producer = nullptr,
    const ::shelf::kernel::Exl3AttnProducer* attn_producer = nullptr,
    BoundaryDeferred* deferred = nullptr,
    const FinalProducer* final_producer = nullptr,
    uint32_t output_slot = UINT32_MAX);

Status direct_linear_bf16(
    const ::shelf::runtime::WeightSlot& w,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    void* output,
    ::shelf::runtime::ValueDType output_dtype,
    uint32_t output_row_stride,
    uint32_t rows,
    hipStream_t stream);

Result<bool> direct_linear_bf16_pair(
    const ::shelf::runtime::WeightSlot& w0,
    void* out0,
    ::shelf::runtime::ValueDType out0_dtype,
    uint32_t out0_row_stride,
    const ::shelf::runtime::WeightSlot& w1,
    void* out1,
    ::shelf::runtime::ValueDType out1_dtype,
    uint32_t out1_row_stride,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    uint32_t rows,
    hipStream_t stream);

Status direct_linear_fp8_block128(
    const ::shelf::runtime::WeightSlot& w,
    const uint8_t* act_codes,
    const float* act_scales,
    uint32_t act_code_stride,
    uint32_t act_scale_stride,
    void* output,
    ::shelf::runtime::ValueDType output_dtype,
    uint32_t output_row_stride,
    uint32_t rows,
    hipStream_t stream);

Status direct_linear_mxfp4(
    const ::shelf::runtime::WeightSlot& w,
    const uint8_t* act_codes,
    const float* act_scales,
    uint32_t act_code_stride,
    uint32_t act_scale_stride,
    void* output,
    ::shelf::runtime::ValueDType output_dtype,
    uint32_t output_row_stride,
    uint32_t rows,
    hipStream_t stream);

Status direct_linear_int8_w32(
    const ::shelf::runtime::WeightSlot& w,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    void* output,
    ::shelf::runtime::ValueDType output_dtype,
    uint32_t output_row_stride,
    uint32_t rows,
    HostExecutionContext& ctx,
    hipStream_t stream);

struct DirectExl3GroupTarget {
    const ::shelf::runtime::WeightSlot* weight = nullptr;
    ::shelf::bf16_t* output = nullptr;
    uint32_t output_stride = 0u;
};

struct DirectExl3BoundaryFusion {
    const ::shelf::bf16_t* res_a = nullptr;
    const ::shelf::bf16_t* res_b = nullptr;
    ::shelf::bf16_t* residual_out = nullptr;
    const ::shelf::bf16_t* norm_weight = nullptr;
    ::shelf::bf16_t* norm_output = nullptr;
    uint32_t res_a_stride = 0u;
    uint32_t res_b_stride = 0u;
    uint32_t residual_out_stride = 0u;
    uint32_t norm_output_stride = 0u;
    float eps = 1e-6f;
    const BoundaryDeferred* deferred = nullptr;
    bool deferred_is_first = true;
};

Result<bool> direct_exl3_grouped_projections(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    uint32_t rows,
    uint32_t count,
    const DirectExl3GroupTarget* targets,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const DirectExl3BoundaryFusion* boundary = nullptr,
    ::shelf::bf16_t* b1_swiglu_out = nullptr,
    uint32_t b1_swiglu_stride = 0u);

Result<bool> direct_exl3_norm_prefill_multi(
    const ::shelf::bf16_t* a_ptr,
    uint32_t a_stride,
    const ::shelf::bf16_t* b_ptr,
    uint32_t b_stride,
    ::shelf::bf16_t* res_out,
    uint32_t res_out_stride,
    const ::shelf::bf16_t* norm_weight,
    float eps,
    bool norm_zero_offset,
    ::shelf::bf16_t* norm_out_optional,
    uint32_t norm_out_stride,
    uint32_t rows,
    uint32_t features,
    uint32_t count,
    const DirectExl3GroupTarget* targets,
    HostExecutionContext& ctx,
    hipStream_t stream);

}
