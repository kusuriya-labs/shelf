#pragma once
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/core/status.h>
#include <shelf/runtime/program/kernel_id.h>
#include <shelf/runtime/program/workspace_layout.h>
#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/graph/value_type.h>
#include <shelf/runtime/execution/execution_types.h>
#include <shelf/runtime/execution/row_bucket.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace shelf::runtime {

class IProgramPass;

constexpr uint32_t kMaxIoSlots = 6;
constexpr uint32_t kNoWeight = 0xFFFFFFFFu;
constexpr uint32_t kNoParameter = 0xFFFFFFFFu;
constexpr uint32_t kNoWorkspace = 0xFFFFFFFFu;

enum Exl3LayoutFlags : uint8_t {
    kExl3LayoutNone = 0u,
    kExl3LayoutLinearDense2b = 1u << 0u,
    kExl3LayoutSplit4 = 1u << 1u,
};

constexpr size_t kWeightPayloadBytes =
    sizeof(weights::Bf16PayloadView) > sizeof(weights::BlockQuantPayloadView)
        ? (sizeof(weights::Bf16PayloadView) > sizeof(weights::Exl3PayloadView)
               ? sizeof(weights::Bf16PayloadView)
               : sizeof(weights::Exl3PayloadView))
        : (sizeof(weights::BlockQuantPayloadView) > sizeof(weights::Exl3PayloadView)
               ? sizeof(weights::BlockQuantPayloadView)
               : sizeof(weights::Exl3PayloadView));

union WeightPayloadView {
    uint8_t zero_bytes[kWeightPayloadBytes]{};
    weights::Bf16PayloadView bf16;
    weights::BlockQuantPayloadView block;
    weights::Exl3PayloadView exl3;
};

struct WeightSlot {
    quantization::WeightFormat format = quantization::WeightFormat::Bf16;
    quantization::ComputePolicy compute = quantization::ComputePolicy::Default;
    weights::ResidencyKind residency = weights::ResidencyKind::DeviceVram;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t k_padded = 0;
    uint32_t experts = 1;
    uint32_t output_col_offset = 0;
    uint32_t output_col_total = 0;
    uint32_t vocab_offset = 0;
    bool vocab_sharded = false;
    bool prefill_w8a8 = false;
    uint8_t exl3_layout_flags = kExl3LayoutNone;
    ValueDType payload_dtype = ValueDType::BF16;
    WeightPayloadView payload{};

#if defined(__HIPCC__)
    __host__ __device__
#endif
    bool has_exl3_linear_dense2b() const noexcept {
        return (exl3_layout_flags & kExl3LayoutLinearDense2b) != 0u;
    }

#if defined(__HIPCC__)
    __host__ __device__
#endif
    bool has_exl3_split4() const noexcept {
        return (exl3_layout_flags & kExl3LayoutSplit4) != 0u;
    }

#if defined(__HIPCC__)
    __host__ __device__
#endif
    const ::shelf::quantization::exl3::RateBlock* exl3_rate_blocks() const noexcept {
        return format == quantization::WeightFormat::Exl3Mul24
            ? static_cast<const ::shelf::quantization::exl3::RateBlock*>(payload.exl3.rate_blocks)
            : nullptr;
    }
};

static_assert(std::is_trivially_copyable_v<WeightSlot>);

struct WeightTableView {
    const WeightSlot* slots = nullptr;
    size_t count = 0;
    WeightSlot at(size_t index) const {
        return slots != nullptr ? slots[index] : WeightSlot{};
    }
};

struct StaticParameterSlot {
    const void* device_ptr = nullptr;
    uint32_t elements = 0;
    ValueDType dtype = ValueDType::BF16;
};

struct StaticParameterTableView {
    const StaticParameterSlot* slots = nullptr;
    size_t count = 0;
};

enum class DispatchFusionKind : uint8_t {
    NONE = 0,
    SWIGLU_FP8_QUANT = 1,
    RMS_NORM_FP8_QUANT = 2,
    RESIDUAL_RMS_NORM_FP8_QUANT = 3,
    SWIGLU_MXFP4_QUANT = 4,
    RMS_NORM_MXFP4_QUANT = 5,
    RESIDUAL_RMS_NORM_MXFP4_QUANT = 6,
    SILU_FP8_QUANT = 7,
};

struct DispatchBinding {
    KernelId kernel_id = KernelId::EMBEDDING_LOOKUP;
    uint32_t workspace_slot = kNoWorkspace;
    uint32_t descriptor_slot = 0;
    uint32_t weight_index = kNoWeight;
    uint32_t host_weight_index = kNoWeight;
    float scalar_a = 1.0f;
    float scalar_b = 0.0f;
    uint32_t rotary_dim = 0;
    uint32_t rope_table_index = 0;
    uint32_t input_slots[kMaxIoSlots] = {};
    uint32_t input_count = 0;
    uint32_t output_slots[kMaxIoSlots] = {};
    uint32_t output_count = 0;
    uint32_t parameter_index0 = kNoParameter;
    uint32_t parameter_index1 = kNoParameter;
    uint32_t group_size = 0;
    uint32_t flags = 0;
    uint32_t compute_spec = 0;
    uint32_t activation_kp = 0;
    uint32_t activation_max_rows = 0;
    uint32_t activation_code_stride = 0;
    uint32_t activation_scale_stride = 0;
    uint32_t scratch_slot = kNoWorkspace;
    uint32_t scratch_tokens = 0;
    uint32_t scratch_experts = 0;
    uint32_t scratch_top_k = 0;
    uint32_t scratch_logit_experts = 0;
    uint32_t scratch_expert_begin = 0;
    DispatchFusionKind prematched_fusion = DispatchFusionKind::NONE;
    uint8_t prematched_fusion_span = 0;
    bool prematched_fusion_validated = false;
    uint32_t cvec_layer = UINT32_MAX;
};

enum class ValueStorage : uint8_t {
    EXTERNAL_INPUT = 0,
    EXTERNAL_OUTPUT = 1,
    WORKSPACE = 2,
    WORKSPACE_VIEW = 3,
    WEIGHT = 4,
    STATE = 5,
};

struct ValueBinding {
    ValueId logical_value;
    ValueStorage storage = ValueStorage::WORKSPACE;
    ValueDType dtype = ValueDType::BF16;
    ValueRowDomain row_domain = ValueRowDomain::TOKEN_ROWS;
    uint32_t slot = 0;
    uint32_t feature_count = 0;
    uint32_t row_stride = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct StateBinding {
    StateId state;
    PrimitiveStateKind kind = PrimitiveStateKind::KV_CACHE;
    uint32_t state_index = 0;
    uint32_t slot = 0;
};

struct Program {
    RowBucket row_bucket = RowBucket::R16;
    ExecutionClass execution_class = ExecutionClass::DECODE;
    WorkspaceLayout workspace;
    std::vector<DispatchBinding> dispatches;
    std::vector<uint32_t> dispatch_source_node;
    std::vector<ValueBinding> values;
    std::vector<StateBinding> states;
    uint32_t weight_slot_count = 0;
    uint32_t parameter_slot_count = 0;
    uint32_t external_input_count = 0;
    uint32_t external_output_count = 0;
    uint32_t plan_scratch_slot = kNoWorkspace;
    uint64_t layout_fingerprint = 0;

    Status validate() const;
    bool has_exclusive_workspace_input(size_t command, uint32_t input) const noexcept;

    const ValueBinding* find_value(ValueId v) const noexcept {
        for (const auto& b : values) {
            if (b.logical_value.id == v.id) return &b;
        }
        return nullptr;
    }
};

struct ProgramSet {
    static constexpr size_t kRowBucketCount = 10;
    std::array<Program, kRowBucketCount> programs;

    Program* resolve(RowBucket bucket);
    const Program* resolve(RowBucket bucket) const;
};

struct ProgramBuildOptions {
    bool validate_workspace = true;
    bool no_workspace_reuse = false;
    uint32_t max_token_rows = 0;
    uint32_t max_output_rows = 0;
    const std::vector<const IProgramPass*>* custom_passes = nullptr;
};

Result<Program> build_program(
    const PrimitiveGraph& graph,
    const WeightTableView& weights,
    RowBucket bucket,
    ExecutionClass execution_class,
    const ProgramBuildOptions& options);

Result<ProgramSet> build_program_set(
    const PrimitiveGraph& graph,
    const WeightTableView& weights,
    const StaticParameterTableView& parameters,
    ExecutionClass execution_class,
    const ProgramBuildOptions& options);

}
