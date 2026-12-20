#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/kernels/fused/qwen4_flashnext/megakernel.h>
#include <shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h>
#include "detail/verify_body.h"

namespace shelf::kernel {
namespace {

using namespace flashnext_detail;

template <KVCacheDType kKvDType, uint32_t kTpSize>
__device__ __forceinline__ void mcu_qwen4_flashnext_verify_dispatch(
    const Qwen4FlashNextMegakernelArgs* in_args) {
    __shared__ uint64_t* counter;
    if (threadIdx.x == 0u) {
        const auto* record = ::shelf::runtime::gpu_mcu::mcu_chain_rec_ptr();
        counter = ::shelf::runtime::gpu_mcu::mcu_chain_valid(record) ? record->ctr : nullptr;
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    qwen4_flashnext_verify_body<kKvDType, kTpSize>(*in_args);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0u && counter != nullptr) {
        __hip_atomic_fetch_add(counter, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

}

#define SHELF_FN_MCU_VER_ENTRY(name, kv, tp, min_w) \
extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(min_w, 12))) \
void name(const Qwen4FlashNextMegakernelArgs* in_args) { \
    mcu_qwen4_flashnext_verify_dispatch<kv, tp>(in_args); \
}

SHELF_FN_MCU_VER_ENTRY(shelf_gpu_mcu_qwen4_flashnext_verify_bf16_tp1, KVCacheDType::BF16, 1u, 12)
SHELF_FN_MCU_VER_ENTRY(shelf_gpu_mcu_qwen4_flashnext_verify_rotg4_tp1, KVCacheDType::ROTG4, 1u, 12)
SHELF_FN_MCU_VER_ENTRY(shelf_gpu_mcu_qwen4_flashnext_verify_fp8_tp1, KVCacheDType::FP8_E4M3, 1u, 12)
SHELF_FN_MCU_VER_ENTRY(shelf_gpu_mcu_qwen4_flashnext_verify_bf16_tp2, KVCacheDType::BF16, 2u, 12)
SHELF_FN_MCU_VER_ENTRY(shelf_gpu_mcu_qwen4_flashnext_verify_rotg4_tp2, KVCacheDType::ROTG4, 2u, 12)
SHELF_FN_MCU_VER_ENTRY(shelf_gpu_mcu_qwen4_flashnext_verify_fp8_tp2, KVCacheDType::FP8_E4M3, 2u, 12)
SHELF_FN_MCU_VER_ENTRY(shelf_gpu_mcu_qwen4_flashnext_verify_bf16_tp4, KVCacheDType::BF16, 4u, 12)
SHELF_FN_MCU_VER_ENTRY(shelf_gpu_mcu_qwen4_flashnext_verify_rotg4_tp4, KVCacheDType::ROTG4, 4u, 12)
SHELF_FN_MCU_VER_ENTRY(shelf_gpu_mcu_qwen4_flashnext_verify_fp8_tp4, KVCacheDType::FP8_E4M3, 4u, 12)

#undef SHELF_FN_MCU_VER_ENTRY

}
#endif
