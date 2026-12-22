#include "mcu_worker_images.h"

#include <shelf_gpu_mcu_muse_glimmer_mcu_hsaco.inc>

namespace shelf::muse_glimmer {

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_muse_glimmer_image() noexcept {
    return ::shelf::runtime::gpu_mcu::GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_muse_glimmer_mcu_hsaco),
        shelf_gpu_mcu_muse_glimmer_mcu_hsaco_len,
    };
}

}
