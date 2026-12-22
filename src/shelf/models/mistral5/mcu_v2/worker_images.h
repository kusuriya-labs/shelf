#pragma once

#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>

namespace shelf::mistral5::mcu_v2 {

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_ops_image() noexcept;
::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_moe_image() noexcept;
::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_gdp_image() noexcept;
::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_dsa_image() noexcept;
::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_tp_image() noexcept;
::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_mtp_image() noexcept;
::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_ext_linear_image() noexcept;
::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_ctrl_image() noexcept;

}
