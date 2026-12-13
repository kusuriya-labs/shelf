#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/moe/plan_arrays.h>
#include <shelf/kernels/optimized/linear/exl3_family/types.h>
#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>

#include <cstdint>

namespace shelf::runtime::gpu_mcu {

inline constexpr const char* kGpuMcuMoeDecodePlan256Symbol =
    "shelf_gpu_mcu_moe_decode_plan_256";
inline constexpr const char* kGpuMcuMoeDecodePlan512Symbol =
    "shelf_gpu_mcu_moe_decode_plan_512";
inline constexpr const char* kGpuMcuExl3GateUpSwigluR8Nt1Symbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt1";
inline constexpr const char* kGpuMcuExl3GateUpSwigluR8Nt2Symbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt2";
inline constexpr const char* kGpuMcuExl3GateUpSwigluSplitKR8Symbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_splitk_r8";
inline constexpr const char* kGpuMcuExl3GateUpSwigluReduceSymbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_reduce";
inline constexpr const char* kGpuMcuExl3DownR8Nt1Symbol =
    "shelf_gpu_mcu_exl3_grouped_down_r8_nt1";
inline constexpr const char* kGpuMcuExl3DownR8Nt2Symbol =
    "shelf_gpu_mcu_exl3_grouped_down_r8_nt2";
inline constexpr const char* kGpuMcuMoeCombineVec8Symbol =
    "shelf_gpu_mcu_moe_combine_vec8";

struct alignas(16) McuMoeDecodePlanArgs {
    const float* logits = nullptr;
    uint32_t stride = 0;
    uint32_t rows = 0;
    uint32_t capacity = 0;
    uint32_t reserved0 = 0;
    uint32_t* error_word = nullptr;
    uint32_t* route_freq = nullptr;
    ::shelf::kernel::MoePlanArrays plan{};
};

struct alignas(16) McuExl3GateUpSwigluArgs {
    ::shelf::kernel::Exl3GemmArgs gate{};
    ::shelf::kernel::Exl3GemmArgs up{};
    void* act_output = nullptr;
    float* split_partial = nullptr;
    uint32_t act_row_stride = 0;
    uint32_t bf16_intermediate = 0;
    uint32_t splits = 1;
    uint32_t row_stride_p = 1;
};

struct alignas(16) McuMoeCombineVec8Args {
    ::shelf::bf16_t* output = nullptr;
    const ::shelf::bf16_t* expert_output = nullptr;
    const float* sel_weight = nullptr;
    const int32_t* slot_row_of = nullptr;
    const ::shelf::bf16_t* shared_output = nullptr;
    const float* shared_gate_weight = nullptr;
    uint32_t rows = 0;
    uint32_t top_k = 0;
    uint32_t features = 0;
    uint32_t expert_row_stride = 0;
    uint32_t shared_row_stride = 0;
    uint32_t shared_gate_row_stride = 0;
    uint32_t include_experts = 1;
    uint32_t gate_sigmoid = 0;
    uint32_t gate_bf16 = 0;
    uint32_t reserved0 = 0;
};

struct alignas(8) McuPtrArg {
    uint64_t ptr = 0;
};

static_assert(sizeof(McuPtrArg) == 8);

GpuMcuWorkerImage gpu_mcu_moe_router_image();
GpuMcuWorkerImage gpu_mcu_exl3_grouped_image();
GpuMcuWorkerImage gpu_mcu_moe_combine_image();

}
