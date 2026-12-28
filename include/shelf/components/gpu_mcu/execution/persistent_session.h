#pragma once

#include <shelf/core/status.h>
#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/infrastructure/completion.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_runtime.h>
#include <shelf/components/gpu_mcu/workers/moe_worker_abi.h>

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>

namespace shelf::runtime::gpu_mcu {

struct GpuMcuSessionTableSpec {
    uint32_t plan_nodes = 0u;
    uint32_t variant_count = 0u;
    uint32_t ptr_slots = 0u;
    uint32_t kernarg_slots = 64u;
    std::size_t kernarg_slot_stride = 512u;
    uint32_t completion_count = 4u;
};

struct GpuMcuSessionFsmSpec {
    uint32_t plan_id = 0u;
    uint32_t variant_count = 0u;
    uint32_t lds_budget_bytes = kGpuMcuDefaultFsmDynamicLdsBytes;
    uint32_t chain_max_rows = 32u;
    uint32_t queue_ahead_depth = 32u;
    uint32_t doorbell_batch = 8u;
    uint32_t template_source = 1u;
    std::atomic<uint32_t>* active_fsms = nullptr;
    uint32_t max_resident_fsms = 1u;
};

struct GpuMcuEpochWaitOps {
    uint32_t (*load_done)(void* user_data) noexcept = nullptr;
    uint64_t (*load_read_index)(void* user_data) noexcept = nullptr;
    uint64_t (*load_write_index)(void* user_data) noexcept = nullptr;
    bool (*ring_doorbell)(void* user_data, uint64_t doorbell_value) noexcept = nullptr;
    void* user_data = nullptr;
    uint32_t initial_kick_delay_us = 500u;
    uint32_t retry_kick_interval_us = 5000u;
    uint32_t mid_epoch_kick_delay_us = 100000u;
};

Status gpu_mcu_wait_epoch_done_with_ops(
    uint32_t epoch,
    uint32_t timeout_ms,
    const GpuMcuEpochWaitOps& ops,
    uint32_t* out_kicks = nullptr) noexcept;

struct GpuMcuStartupProbeOps {
    Status (*start_resident)(void* user_data) noexcept = nullptr;
    Status (*stop_resident)(void* user_data) noexcept = nullptr;
    bool (*probe_submitted)(void* user_data) noexcept = nullptr;
    uint64_t (*probe_target)(void* user_data) noexcept = nullptr;
    bool (*probe_completed)(void* user_data) noexcept = nullptr;
    uint64_t (*load_read_index)(void* user_data) noexcept = nullptr;
    uint64_t (*load_write_index)(void* user_data) noexcept = nullptr;
    bool (*ring_doorbell)(void* user_data, uint64_t doorbell_value) noexcept = nullptr;
    void* user_data = nullptr;
    uint32_t max_attempts = 4u;
    uint32_t probe_timeout_ms = 250u;
    uint32_t kick_delay_us = 50000u;
    uint32_t retry_backoff_us = 2000u;
};

Status gpu_mcu_ensure_started_with_probe_ops(
    const GpuMcuStartupProbeOps& ops,
    uint32_t* out_kicks = nullptr,
    uint32_t* out_retries = nullptr) noexcept;

class GpuMcuPersistentSession {
public:
    GpuMcuPersistentSession() = default;
    ~GpuMcuPersistentSession() noexcept { (void)shutdown(); }

    GpuMcuPersistentSession(const GpuMcuPersistentSession&) = delete;
    GpuMcuPersistentSession& operator=(const GpuMcuPersistentSession&) = delete;

    Status init_substrate(
        int device,
        std::span<const GpuMcuCoopImageRequirement> coop_images,
        uint32_t control_wgps = 1u,
        uint32_t fsm_dynamic_lds_bytes = kGpuMcuDefaultFsmDynamicLdsBytes);

    Status init_noncoop_substrate(
        int device,
        uint32_t control_wgps = 1u,
        uint32_t queue_size = kAqlDefaultQueueSize);

    Status allocate_tables(const GpuMcuSessionTableSpec& spec);

    Status upload_tables(
        const McuPtrArg* h_ptrs, std::size_t ptr_count,
        const McuPlanNode* h_plan, std::size_t node_count,
        const McuKernelVariantDesc* h_vars, std::size_t var_count,
        const GpuMcuRetainedPacket* h_ret, std::size_t ret_count,
        const McuKernargSourceDesc* h_srcs, std::size_t src_count,
        const McuRuntimeNodeBinding* h_bind, std::size_t bind_count);

    Status upload_variant_slot(
        uint32_t variant_id,
        const McuKernelVariantDesc& var,
        const GpuMcuRetainedPacket& ret);

    Status upload_plan_slice(
        uint32_t pc_begin,
        const McuPlanNode* h_plan,
        const McuKernargSourceDesc* h_srcs,
        const McuRuntimeNodeBinding* h_bind,
        std::size_t count);

    Status create_and_configure_fsm(const GpuMcuSessionFsmSpec& spec);

    Status ensure_started(hipStream_t reset_stream, bool* started_now = nullptr);
    Status stop_resident() noexcept;
    Status wait_stream(hipStream_t stream, uint32_t timeout_ms) noexcept {
        const Status st = stream_wait_.wait(stream, timeout_ms);
        if (!st.ok()) stream_failed_ = true;
        return st;
    }

    uint32_t next_epoch() noexcept;
    uint32_t current_epoch() const noexcept { return host_epoch_; }
    Status wait_epoch_done(
        uint32_t epoch,
        uint32_t timeout_ms,
        uint32_t* out_kicks = nullptr) noexcept;
    uint64_t host_doorbell_kicks() const noexcept { return host_doorbell_kicks_; }
    uint64_t startup_probe_retries() const noexcept { return startup_probe_retries_; }

    Status stop_and_drain_for_shutdown() noexcept;
    bool safe_to_free() const noexcept {
        return !stream_failed_ && !controller_.fsm().valid() && !substrate_.worker_stop_failed;
    }
    Status release_resources() noexcept;
    Status shutdown() noexcept;

    int device() const noexcept { return device_; }
    hipStream_t copy_stream() const noexcept { return copy_stream_; }
    const GpuMcuWorkerSelection& selection() const noexcept { return substrate_.selection; }
    bool shared_wgp() const noexcept { return substrate_.selection.shared_wgp; }
    uint32_t active_grid() const noexcept { return substrate_.selection.active_grid; }
    GpuMcuCuPartition& partition() noexcept { return substrate_.partition; }
    const GpuMcuCuPartition& partition() const noexcept { return substrate_.partition; }
    GpuMcuAqlQueue& queue() noexcept { return substrate_.queue; }
    const GpuMcuAqlQueue& queue() const noexcept { return substrate_.queue; }
    GpuMcuFsm& fsm() noexcept { return controller_.fsm(); }
    const GpuMcuFsm& fsm() const noexcept { return controller_.fsm(); }
    GpuMcuFsmResidentController& controller() noexcept { return controller_; }
    const GpuMcuFsmResidentController& controller() const noexcept { return controller_; }
    bool worker_stop_failed() const noexcept { return substrate_.worker_stop_failed; }

    McuPtrArg* ptr_args() const noexcept { return ptr_args_; }
    McuRuntimeNodeBinding* bindings() const noexcept { return bindings_; }
    uint32_t* signals_host() const noexcept { return signals_host_; }
    uint32_t* signals_dev() const noexcept { return signals_dev_; }

private:
    Status init_startup_probe_dispatch();

    int device_ = -1;
    uint32_t host_epoch_ = 0u;
    bool needs_post_start_kick_ = false;
    uint64_t host_doorbell_kicks_ = 0u;
    uint64_t startup_probe_retries_ = 0u;
    uint32_t startup_probe_gen_ = 0u;
    bool startup_probe_dispatch_ready_ = false;
    GpuMcuAqlCodeObject* startup_probe_code_ = nullptr;
    GpuMcuKernargRegion startup_probe_kernarg_{};
    GpuMcuCompletion* startup_probe_completion_host_ = nullptr;
    GpuMcuCompletion* startup_probe_completion_dev_ = nullptr;
    GpuMcuRetainedPacket startup_probe_packet_{};
    hipStream_t copy_stream_ = nullptr;
    GpuMcuStreamWait stream_wait_{};
    bool stream_failed_ = false;
    GpuMcuWorkerSubstrate substrate_{};
    GpuMcuFsmResidentController controller_{};
    std::atomic<uint32_t> local_active_fsms_{0u};
    GpuMcuSessionTableSpec table_spec_{};

    void* vram_kernarg_ = nullptr;
    uint32_t* output_dummy_ = nullptr;
    uint64_t* timestamps_dummy_ = nullptr;
    uint64_t* chain_counter_ = nullptr;
    GpuMcuDeviceCompletion* completions_ = nullptr;
    McuPlanNode* plan_ = nullptr;
    McuKernelVariantDesc* variants_ = nullptr;
    GpuMcuRetainedPacket* retained_ = nullptr;
    McuKernargSourceDesc* sources_ = nullptr;
    McuRuntimeNodeBinding* bindings_ = nullptr;
    McuPtrArg* ptr_args_ = nullptr;
    GpuMcuFsmRunContext* device_run_ctx_ = nullptr;
    uint32_t* signals_host_ = nullptr;
    uint32_t* signals_dev_ = nullptr;
};

}
