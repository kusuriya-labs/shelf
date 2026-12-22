#pragma once

#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>

namespace shelf::muse_glimmer {

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_muse_glimmer_image() noexcept;
::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_muse_glimmer_split_image() noexcept;

}
