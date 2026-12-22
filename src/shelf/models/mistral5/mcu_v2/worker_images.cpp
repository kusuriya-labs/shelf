#include "worker_images.h"

#include <shelf_gpu_mcu_m5_ops_hsaco.inc>
#include <shelf_gpu_mcu_m5_moe_hsaco.inc>
#include <shelf_gpu_mcu_m5_gdp_hsaco.inc>
#include <shelf_gpu_mcu_m5_dsa_hsaco.inc>
#include <shelf_gpu_mcu_m5_tp_hsaco.inc>
#include <shelf_gpu_mcu_m5_mtp_hsaco.inc>
#include <shelf_gpu_mcu_m5_ext_linear_hsaco.inc>
#include <shelf_gpu_mcu_m5_ctrl_hsaco.inc>

namespace shelf::mistral5::mcu_v2 {

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_ops_image() noexcept {
    return ::shelf::runtime::gpu_mcu::GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_m5_ops_hsaco),
        shelf_gpu_mcu_m5_ops_hsaco_len,
    };
}

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_moe_image() noexcept {
    return ::shelf::runtime::gpu_mcu::GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_m5_moe_hsaco),
        shelf_gpu_mcu_m5_moe_hsaco_len,
    };
}

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_gdp_image() noexcept {
    return ::shelf::runtime::gpu_mcu::GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_m5_gdp_hsaco),
        shelf_gpu_mcu_m5_gdp_hsaco_len,
    };
}

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_dsa_image() noexcept {
    return ::shelf::runtime::gpu_mcu::GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_m5_dsa_hsaco),
        shelf_gpu_mcu_m5_dsa_hsaco_len,
    };
}

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_tp_image() noexcept {
    return ::shelf::runtime::gpu_mcu::GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_m5_tp_hsaco),
        shelf_gpu_mcu_m5_tp_hsaco_len,
    };
}

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_mtp_image() noexcept {
    return ::shelf::runtime::gpu_mcu::GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_m5_mtp_hsaco),
        shelf_gpu_mcu_m5_mtp_hsaco_len,
    };
}

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_ext_linear_image() noexcept {
    return ::shelf::runtime::gpu_mcu::GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_m5_ext_linear_hsaco),
        shelf_gpu_mcu_m5_ext_linear_hsaco_len,
    };
}

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_m5_ctrl_image() noexcept {
    return ::shelf::runtime::gpu_mcu::GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_m5_ctrl_hsaco),
        shelf_gpu_mcu_m5_ctrl_hsaco_len,
    };
}

}
