#pragma once

#include <shelf/core/status.h>
#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/runtime/mtp/mtp_drafter.h>

#include <cstdint>
#include <span>

namespace shelf::qwen4 {

const ::shelf::runtime::mtp::MtpBatchBackend* mcu_batch_mtp_backend() noexcept;

::shelf::runtime::gpu_mcu::GpuMcuWorkerImage gpu_mcu_qwen4_batch_mtp_image(bool g128) noexcept;

}
