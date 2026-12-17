#if defined(SHELF_GPU_MCU_HSACO)
#include "detail/mcu_verify_body.h"

namespace shelf::kernel {

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_verify_rotg4(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::ROTG4, false, false, false>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_verify_bf16(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::BF16, false, false, false>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_verify_fp8(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::FP8_E4M3, false, false, false>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_verify_rotg4_m5(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::ROTG4, false, false, true>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_verify_bf16_m5(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::BF16, false, false, true>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_verify_fp8_m5(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::FP8_E4M3, false, false, true>(in_args);
}

}
#endif
