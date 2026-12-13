#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>

#include <shelf_gpu_mcu_probe_worker_hsaco.inc>

namespace shelf::runtime::gpu_mcu {

GpuMcuWorkerImage gpu_mcu_worker_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_probe_worker_hsaco),
        shelf_gpu_mcu_probe_worker_hsaco_len,
    };
}

}
