#include "mcu_worker_images.h"

#include <shelf_gpu_mcu_qwen4_batch_decode_hsaco.inc>
#include <shelf_gpu_mcu_qwen4_batch_decode_m16_hsaco.inc>
#include <shelf_gpu_mcu_qwen4_mtp_draft_hsaco.inc>
#include <shelf_gpu_mcu_qwen4_verify_hsaco.inc>

namespace shelf::qwen4 {

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_qwen4_verify_image() noexcept {
    return ::shelf::runtime::gpu_mcu::GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qwen4_verify_hsaco),
        shelf_gpu_mcu_qwen4_verify_hsaco_len,
    };
}

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_qwen4_batch_decode_image() noexcept {
    return ::shelf::runtime::gpu_mcu::GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qwen4_batch_decode_hsaco),
        shelf_gpu_mcu_qwen4_batch_decode_hsaco_len,
    };
}

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_qwen4_batch_decode_m16_image() noexcept {
    return ::shelf::runtime::gpu_mcu::GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qwen4_batch_decode_m16_hsaco),
        shelf_gpu_mcu_qwen4_batch_decode_m16_hsaco_len,
    };
}

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_qwen4_mtp_draft_image() noexcept {
    return ::shelf::runtime::gpu_mcu::GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_qwen4_mtp_draft_hsaco),
        shelf_gpu_mcu_qwen4_mtp_draft_hsaco_len,
    };
}

}
