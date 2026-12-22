#include <shelf/components/gpu_mcu/infrastructure/worker_runtime.h>
#include <shelf/components/gpu_mcu/mcu_policy.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <utility>

namespace shelf::runtime::gpu_mcu {

Status GpuMcuWorkerSubstrate::drain_and_shutdown_queue(uint32_t timeout_ms) noexcept {
    if (worker_stop_failed) {
        return Status::invalid_state("GPU-MCU workers previously failed to stop",
                                     __FILE__, __LINE__);
    }
    if (!queue.valid()) return Status::make_ok();
    if (const Status drained = queue.drain_after_producer_stop(timeout_ms); !drained.ok()) {
        worker_stop_failed = true;
        return drained;
    }
    const Status closed = queue.shutdown();
    if (!closed.ok()) {
        worker_stop_failed = true;
    }
    return closed;
}

Status GpuMcuWorkerSubstrate::shutdown(uint32_t timeout_ms) noexcept {
    Status first = Status::make_ok();
    auto note = [&](Status s) {
        if (!s.ok() && first.ok()) first = s;
    };
    note(drain_and_shutdown_queue(timeout_ms));
    if (worker_stop_failed) return first;
    note(partition.shutdown());
    selection = GpuMcuWorkerSelection{};
    return first;
}

Result<GpuMcuWorkerSelection> gpu_mcu_select_coop_grid(
    int device,
    std::span<const GpuMcuCoopImageRequirement> images,
    uint32_t control_wgps,
    uint32_t fsm_dynamic_lds_bytes) {
    if (device < 0 || control_wgps == 0u || images.empty()) {
        return Status::invalid_argument("invalid GPU-MCU coop grid selection arguments",
                                        __FILE__, __LINE__);
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
        return Status::hip_error("hipGetDeviceProperties", "query failed",
                                 __FILE__, __LINE__);
    }
    if (!gpu_mcu_device_props_supported(prop)) {
        return Status::unsupported("GPU-MCU requires a 32-WGP RDNA4 GPU",
                                   __FILE__, __LINE__);
    }
    const uint32_t total_wgps = static_cast<uint32_t>(prop.multiProcessorCount);
    if (total_wgps <= control_wgps) {
        return Status::invalid_argument("control WGP must leave worker WGPs",
                                        __FILE__, __LINE__);
    }
    const uint32_t shared_grid = gpu_mcu_shared_wgp_grid(total_wgps);
    const uint32_t isolated_grid = gpu_mcu_isolated_wgp_grid(total_wgps, control_wgps);

    auto all_fit = [&](uint32_t grid, const GpuMcuSharedWgpKernelResource* shared_fsm) -> bool {
        return std::all_of(images.begin(), images.end(), [&](const GpuMcuCoopImageRequirement& req) {
            return gpu_mcu_coop_image_fits(
                device, req.image, req.symbols, grid, shared_fsm, control_wgps);
        });
    };

    if (gpu_mcu_shared_wgp_env_enabled()) {
        auto fsm_res = gpu_mcu_query_fsm_kernel_resource(fsm_dynamic_lds_bytes);
        if (fsm_res.ok() && all_fit(shared_grid, &fsm_res.value())) {
            GpuMcuWorkerSelection sel{};
            sel.shared_wgp = true;
            sel.total_wgps = total_wgps;
            sel.control_wgps = control_wgps;
            sel.worker_wgps = total_wgps;
            sel.active_grid = shared_grid;
            return sel;
        }
    }

    if (!all_fit(isolated_grid, nullptr)) {
        return Status::invalid_state("GPU-MCU cooperative grid exceeds worker capacity",
                                     __FILE__, __LINE__);
    }
    GpuMcuWorkerSelection sel{};
    sel.shared_wgp = false;
    sel.total_wgps = total_wgps;
    sel.control_wgps = control_wgps;
    sel.worker_wgps = total_wgps - control_wgps;
    sel.active_grid = isolated_grid;
    return sel;
}

Result<GpuMcuWorkerSubstrate> gpu_mcu_create_worker_substrate(
    int device,
    std::span<const GpuMcuCoopImageRequirement> images,
    uint32_t control_wgps,
    uint32_t fsm_dynamic_lds_bytes,
    uint32_t queue_size) {
    (void)resolve_runtime_mcu_policy(device, true);
    auto sel = gpu_mcu_select_coop_grid(device, images, control_wgps, fsm_dynamic_lds_bytes);
    if (!sel.ok()) return sel.status();

    auto part = GpuMcuCuPartition::create(device, control_wgps, sel.value().shared_wgp);
    if (!part.ok()) return part.status();

    GpuMcuWorkerSubstrate out{};
    out.selection = sel.value();
    out.partition = part.release();

    auto q = GpuMcuAqlQueue::create_with_mask(
        device, AqlQueueOwner::GpuMcu, queue_size,
        out.partition.hsa_worker_cu_mask_view());
    if (!q.ok()) {
        (void)out.partition.shutdown();
        return q.status();
    }
    out.queue = q.release();
    return out;
}

Result<GpuMcuWorkerSubstrate> gpu_mcu_create_noncoop_worker_substrate(
    int device,
    uint32_t control_wgps,
    uint32_t queue_size) {
    if (device < 0 || control_wgps == 0u) {
        return Status::invalid_argument("invalid non-coop GPU-MCU substrate arguments",
                                        __FILE__, __LINE__);
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
        return Status::hip_error("hipGetDeviceProperties", "query failed",
                                 __FILE__, __LINE__);
    }
    if (!gpu_mcu_device_props_supported(prop)) {
        return Status::unsupported("GPU-MCU requires a 32-WGP RDNA4 GPU",
                                   __FILE__, __LINE__);
    }
    const uint32_t total_wgps = static_cast<uint32_t>(prop.multiProcessorCount);
    if (total_wgps <= control_wgps) {
        return Status::invalid_argument("control WGP must leave worker WGPs",
                                        __FILE__, __LINE__);
    }

    auto part = GpuMcuCuPartition::create(device, control_wgps, true);
    if (!part.ok()) return part.status();

    GpuMcuWorkerSubstrate out{};
    out.selection.shared_wgp = true;
    out.selection.total_wgps = total_wgps;
    out.selection.control_wgps = control_wgps;
    out.selection.worker_wgps = total_wgps;
    out.selection.active_grid = gpu_mcu_shared_wgp_grid(total_wgps);
    out.partition = part.release();

    auto q = GpuMcuAqlQueue::create_with_mask(
        device, AqlQueueOwner::GpuMcu, queue_size,
        out.partition.hsa_worker_cu_mask_view());
    if (!q.ok()) {
        (void)out.partition.shutdown();
        return q.status();
    }
    out.queue = q.release();
    return out;
}

}
