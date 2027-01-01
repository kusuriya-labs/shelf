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

struct SrdRmsNormProducer {
    const ::shelf::bf16_t* a = nullptr;
    const ::shelf::bf16_t* b = nullptr;
    ::shelf::bf16_t* residual_out = nullptr;
    const ::shelf::bf16_t* weight = nullptr;
    ::shelf::bf16_t* norm_out = nullptr;
    float eps = 1e-6f;
    uint32_t a_stride = 0u;
    uint32_t b_stride = 0u;
};

struct SrdPrequantOverride {
    int8_t* x_q = nullptr;
    float* scale_a = nullptr;
    uint64_t ctl_offset = 0u;
    uint64_t ctl_reserved = 0u;
};

struct SrdM1ResidualEpilogue {
    const void* add_input = nullptr;
    void* output = nullptr;
};

struct DirectSrdGroupTarget {
    const ::shelf::runtime::WeightSlot* weight = nullptr;
    void* output = nullptr;
    ::shelf::runtime::ValueDType output_dtype = ::shelf::runtime::ValueDType::BF16;
    uint32_t output_stride = 0u;
    bool skip_row_perm = false;
};

bool srd_fusion_allowed(const HostExecutionContext& ctx) noexcept;

Status direct_linear_srd(
    const ::shelf::runtime::WeightSlot& w,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    void* output,
    ::shelf::runtime::ValueDType output_dtype,
    uint32_t output_row_stride,
    uint32_t rows,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const ::shelf::kernel::Exl3SwigluProducer* swiglu = nullptr,
    const ::shelf::kernel::Exl3GdnProducer* gdn = nullptr,
    const ::shelf::kernel::Exl3AttnProducer* attn = nullptr,
    bool skip_row_perm = false,
    const int32_t* swiglu_gate_perm = nullptr,
    const int32_t* swiglu_up_perm = nullptr,
    const SrdRmsNormProducer* rms_norm = nullptr,
    const SrdPrequantOverride* prequant = nullptr,
    const int32_t* gdn_z_perm = nullptr,
    const SrdM1ResidualEpilogue* m1_res_epi = nullptr);

uint32_t direct_srd_norm_decode_m1_count(
    uint32_t rows,
    uint32_t features,
    uint32_t total_consumers,
    const DirectSrdGroupTarget* targets,
    const HostExecutionContext& ctx) noexcept;

Result<bool> direct_srd_norm_decode_m1(
    const ::shelf::bf16_t* a_ptr,
    uint32_t a_stride,
    const ::shelf::bf16_t* b_ptr,
    uint32_t b_stride,
    ::shelf::bf16_t* res_out,
    const ::shelf::bf16_t* norm_weight,
    float eps,
    ::shelf::bf16_t* norm_buf,
    uint32_t rows,
    uint32_t features,
    uint32_t total_consumers,
    const DirectSrdGroupTarget* targets,
    uint32_t& out_launched_count,
    HostExecutionContext& ctx,
    hipStream_t stream);

uint32_t direct_srd_norm_prefill_multi_count(
    uint32_t rows,
    uint32_t features,
    uint32_t max_targets,
    const ::shelf::runtime::WeightSlot* const* target_weights,
    bool has_b_perm,
    const HostExecutionContext& ctx) noexcept;

Result<bool> direct_srd_norm_prefill_multi(
    const ::shelf::bf16_t* a_ptr,
    uint32_t a_stride,
    const ::shelf::bf16_t* b_ptr,
    uint32_t b_stride,
    const int32_t* b_row_perm,
    ::shelf::bf16_t* res_out,
    uint32_t res_out_stride,
    const ::shelf::bf16_t* norm_weight,
    float eps,
    ::shelf::bf16_t* norm_buf,
    uint32_t norm_out_stride,
    uint32_t rows,
    uint32_t features,
    uint32_t total_consumers,
    const DirectSrdGroupTarget* targets,
    uint32_t& out_launched_count,
    HostExecutionContext& ctx,
    hipStream_t stream);

struct DirectSrdSharedNormFusion {
    const ::shelf::bf16_t* res_base = nullptr;
    uint32_t res_base_stride = 0u;
    const ::shelf::bf16_t* post_in = nullptr;
    uint32_t post_in_stride = 0u;
    const int32_t* post_in_row_perm = nullptr;
    const ::shelf::bf16_t* post_norm_weight = nullptr;
    float post_eps = 1e-6f;
    ::shelf::bf16_t* res_out = nullptr;
    uint32_t res_out_stride = 0u;
    const ::shelf::bf16_t* pre_norm_weight = nullptr;
    float pre_eps = 1e-6f;
};

bool srd_shared_norm_eligible(
    uint32_t rows,
    uint32_t features,
    uint32_t max_out_features,
    uint32_t consumer_count,
    const HostExecutionContext& ctx) noexcept;

Result<bool> direct_srd_shared_norm_quant(
    const DirectSrdSharedNormFusion& norm,
    const ::shelf::runtime::WeightSlot& ref_weight,
    uint32_t max_out_features,
    uint32_t consumer_count,
    uint32_t rows,
    uint32_t features,
    SrdPrequantOverride (&out_prequant)[4],
    HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_srd_prequant_projections(
    uint32_t rows,
    uint32_t features,
    uint32_t count,
    const DirectSrdGroupTarget* targets,
    const SrdPrequantOverride* prequant,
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
