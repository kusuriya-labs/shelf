#pragma once
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/runtime/program/program.h>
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

Result<KernelMode> read_kernel_mode();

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

Result<OptimizedLaunchResult> try_launch_linear_exl3_mul24(
    const ::shelf::runtime::Program&, const ::shelf::runtime::DispatchBinding&,
    HostExecutionContext&, hipStream_t, const ::shelf::kernel::Exl3SwigluProducer* = nullptr,
    const ::shelf::kernel::Exl3GdnProducer* = nullptr,
    const ::shelf::kernel::Exl3AttnProducer* = nullptr, BoundaryDeferred* = nullptr,
    const FinalProducer* = nullptr);
Result<OptimizedLaunchResult> try_launch_linear_exl3_with_boundary(
    const ::shelf::runtime::Program&, size_t, size_t, HostExecutionContext&, hipStream_t,
    const ::shelf::kernel::Exl3SwigluProducer* = nullptr,
    const ::shelf::kernel::Exl3GdnProducer* = nullptr,
    const ::shelf::kernel::Exl3AttnProducer* = nullptr);
Result<OptimizedLaunchResult> try_launch_rmsnorm(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_activation_quantize(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);
Result<OptimizedLaunchResult> try_launch_optimized(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    HostExecutionContext& ctx,
    hipStream_t stream,
    size_t dispatch_end);

}
