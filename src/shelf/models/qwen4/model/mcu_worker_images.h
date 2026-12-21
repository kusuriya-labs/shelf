#pragma once

#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>

namespace shelf::qwen4 {

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_qwen4_verify_image() noexcept;
::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_qwen4_batch_decode_image() noexcept;
::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_qwen4_batch_decode_m16_image() noexcept;
::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_qwen4_mtp_draft_image() noexcept;

}
