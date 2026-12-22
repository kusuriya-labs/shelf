#pragma once

#include <shelf/core/status.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>

#include <cstdint>
#include <span>

namespace shelf::runtime::gpu_mcu {

struct GpuMcuCoopImageRequirement {
    GpuMcuWorkerImage image{};
    std::span<const char* const> symbols{};
};

struct GpuMcuWorkerSelection {
    bool shared_wgp = false;
    uint32_t total_wgps = 0u;
    uint32_t control_wgps = 1u;
    uint32_t worker_wgps = 0u;
    uint32_t active_grid = 0u;
};

struct GpuMcuWorkerSubstrate {
    GpuMcuWorkerSelection selection{};
    GpuMcuCuPartition partition;
    GpuMcuAqlQueue queue;
    bool worker_stop_failed = false;

    bool valid() const noexcept { return partition.valid() && queue.valid(); }
    Status drain_and_shutdown_queue(uint32_t timeout_ms = 5000u) noexcept;
    Status shutdown(uint32_t timeout_ms = 5000u) noexcept;
};

Result<GpuMcuWorkerSelection> gpu_mcu_select_coop_grid(
    int device,
    std::span<const GpuMcuCoopImageRequirement> images,
    uint32_t control_wgps = 1u,
    uint32_t fsm_dynamic_lds_bytes = kGpuMcuDefaultFsmDynamicLdsBytes);

Result<GpuMcuWorkerSubstrate> gpu_mcu_create_worker_substrate(
    int device,
    std::span<const GpuMcuCoopImageRequirement> images,
    uint32_t control_wgps = 1u,
    uint32_t fsm_dynamic_lds_bytes = kGpuMcuDefaultFsmDynamicLdsBytes,
    uint32_t queue_size = kAqlDefaultQueueSize);

Result<GpuMcuWorkerSubstrate> gpu_mcu_create_noncoop_worker_substrate(
    int device,
    uint32_t control_wgps = 1u,
    uint32_t queue_size = kAqlDefaultQueueSize);

}
