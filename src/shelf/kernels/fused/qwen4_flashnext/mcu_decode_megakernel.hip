#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/kernels/fused/qwen4_flashnext/megakernel.h>
#include <shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h>
#include "detail/decode_body.h"

namespace shelf::kernel {
namespace {

using namespace flashnext_detail;

template <KVCacheDType kKvDType, uint32_t kTpSize>
__device__ __forceinline__ void mcu_qwen4_flashnext_decode_dispatch(
    const Qwen4FlashNextMegakernelArgs* in_args) {
    __shared__ uint64_t* counter;
    if (threadIdx.x == 0u) {
        const auto* record = ::shelf::runtime::gpu_mcu::mcu_chain_rec_ptr();
        counter = ::shelf::runtime::gpu_mcu::mcu_chain_valid(record) ? record->ctr : nullptr;
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    qwen4_flashnext_decode_body<kKvDType, kTpSize>(*in_args);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0u && counter != nullptr) {
        __hip_atomic_fetch_add(counter, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

}

#define SHELF_FN_MCU_DEC_ENTRY(name, kv, tp) \
extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12))) \
void name(const Qwen4FlashNextMegakernelArgs* in_args) { \
    mcu_qwen4_flashnext_decode_dispatch<kv, tp>(in_args); \
}

SHELF_FN_MCU_DEC_ENTRY(shelf_gpu_mcu_qwen4_flashnext_decode_bf16_tp1, KVCacheDType::BF16, 1u)
SHELF_FN_MCU_DEC_ENTRY(shelf_gpu_mcu_qwen4_flashnext_decode_rotg4_tp1, KVCacheDType::ROTG4, 1u)
SHELF_FN_MCU_DEC_ENTRY(shelf_gpu_mcu_qwen4_flashnext_decode_fp8_tp1, KVCacheDType::FP8_E4M3, 1u)
SHELF_FN_MCU_DEC_ENTRY(shelf_gpu_mcu_qwen4_flashnext_decode_bf16_tp2, KVCacheDType::BF16, 2u)
SHELF_FN_MCU_DEC_ENTRY(shelf_gpu_mcu_qwen4_flashnext_decode_rotg4_tp2, KVCacheDType::ROTG4, 2u)
SHELF_FN_MCU_DEC_ENTRY(shelf_gpu_mcu_qwen4_flashnext_decode_fp8_tp2, KVCacheDType::FP8_E4M3, 2u)
SHELF_FN_MCU_DEC_ENTRY(shelf_gpu_mcu_qwen4_flashnext_decode_bf16_tp4, KVCacheDType::BF16, 4u)
SHELF_FN_MCU_DEC_ENTRY(shelf_gpu_mcu_qwen4_flashnext_decode_rotg4_tp4, KVCacheDType::ROTG4, 4u)
SHELF_FN_MCU_DEC_ENTRY(shelf_gpu_mcu_qwen4_flashnext_decode_fp8_tp4, KVCacheDType::FP8_E4M3, 4u)

#undef SHELF_FN_MCU_DEC_ENTRY

}
#endif
