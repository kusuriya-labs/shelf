#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/fused/moe/plan_arrays.h>
#include <shelf/kernels/optimized/linear/exl3_family/types.h>
#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>

#include <cstdint>

namespace shelf::runtime::gpu_mcu {

inline constexpr const char* kGpuMcuMoeDecodePlan256Symbol =
    "shelf_gpu_mcu_moe_decode_plan_256";
inline constexpr const char* kGpuMcuMoeDecodePlan512Symbol =
    "shelf_gpu_mcu_moe_decode_plan_512";
inline constexpr const char* kGpuMcuBf16LinearPairR1Symbol =
    "shelf_gpu_mcu_bf16_exact_rows_pair_r1";
inline constexpr const char* kGpuMcuBf16LinearPairDynSymbol =
    "shelf_gpu_mcu_bf16_exact_rows_pair_dyn";
inline constexpr const char* kGpuMcuExl3GateUpSwigluR8Nt1Symbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt1";
inline constexpr const char* kGpuMcuExl3GateUpSwigluR8Nt1NMajorSymbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt1_nmajor";
inline constexpr const char* kGpuMcuExl3GateUpSwigluR8Nt2Symbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt2";
inline constexpr const char* kGpuMcuExl3GateUpSwigluSplitKR8Symbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_splitk_r8";
inline constexpr const char* kGpuMcuExl3GateUpSwigluSplitKR8NMajorSymbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_splitk_r8_nmajor";
inline constexpr const char* kGpuMcuExl3GateUpSwigluReduceSymbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_reduce";
inline constexpr const char* kGpuMcuExl3DownR8Nt1Symbol =
    "shelf_gpu_mcu_exl3_grouped_down_r8_nt1";
inline constexpr const char* kGpuMcuExl3DownR8Nt1NMajorSymbol =
    "shelf_gpu_mcu_exl3_grouped_down_r8_nt1_nmajor";
inline constexpr const char* kGpuMcuExl3DownR8Nt2Symbol =
    "shelf_gpu_mcu_exl3_grouped_down_r8_nt2";
inline constexpr const char* kGpuMcuMoeCombineVec8Symbol =
    "shelf_gpu_mcu_moe_combine_vec8";
inline constexpr const char* kGpuMcuMoeCombineHyperApplyHc4Symbol =
    "shelf_gpu_mcu_moe_combine_hyper_apply_hc4";
inline constexpr const char* kGpuMcuMoeCombineHyperApplyHc4RmsNormSymbol =
    "shelf_gpu_mcu_moe_combine_hyper_apply_hc4_rmsnorm";

struct alignas(16) McuBf16LinearPairArgs {
    const ::shelf::bf16_t* weight0 = nullptr;
    void* output0 = nullptr;
    uint32_t output_dtype0 = 1u;
    uint32_t n0 = 0u;
    uint32_t output_row_stride0 = 0u;
    uint32_t blocks0 = 0u;
    const ::shelf::bf16_t* weight1 = nullptr;
    void* output1 = nullptr;
    uint32_t output_dtype1 = 1u;
    uint32_t n1 = 0u;
    uint32_t output_row_stride1 = 0u;
    uint32_t rows = 1u;
    const ::shelf::bf16_t* input = nullptr;
    uint32_t k = 0u;
    uint32_t input_row_stride = 0u;
    uint32_t reserved0 = 0u;
};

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
GpuMcuWorkerImage gpu_mcu_bf16_linear_pair_image();

}
