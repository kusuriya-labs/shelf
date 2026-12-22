#pragma once

#include <shelf/kernels/types/program_status.h>
#include <shelf/kernels/types/value_type.h>
#include <shelf/runtime/execution/kernel_id.h>
#include <shelf/runtime/execution/weight_table.h>
#include <cstdint>

namespace shelf::runtime {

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

struct DeviceValueBinding {
    uint32_t logical_value = 0;
    ValueStorage storage = ValueStorage::WORKSPACE;
    ValueDType dtype = ValueDType::BF16;
    ValueRowDomain row_domain = ValueRowDomain::TOKEN_ROWS;
    uint32_t slot = 0;
    uint32_t feature_count = 0;
    uint32_t row_stride = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct DeviceWorkspaceRange {
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct DeviceStateBinding {
    uint32_t slot = 0;
    uint8_t kind = 0;
    uint32_t state_index = 0;
};

struct DeviceProgramView {
    const DeviceValueBinding* values = nullptr;
    uint32_t value_count = 0;
    const void* weight_table = nullptr;
    uint32_t weight_slot_count = 0;
    const void* parameter_table = nullptr;
    uint32_t parameter_slot_count = 0;
    const DeviceWorkspaceRange* workspace_ranges = nullptr;
    uint32_t workspace_range_count = 0;
    const DeviceStateBinding* states = nullptr;
    uint32_t state_count = 0;
    uint64_t workspace_base = 0;
};

}
