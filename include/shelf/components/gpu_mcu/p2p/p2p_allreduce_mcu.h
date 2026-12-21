#pragma once

#include <shelf/core/status.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/components/gpu_mcu/p2p/p2p_barrier_abi.h>

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace shelf::runtime::gpu_mcu {

inline constexpr const char* kGpuMcuP2pAllReduceBurstSymbol =
    "shelf_gpu_mcu_p2p_allreduce_burst";
inline constexpr const char* kGpuMcuP2pPersistentDaemonSymbol =
    "shelf_gpu_mcu_p2p_persistent_daemon";
inline constexpr const char* kGpuMcuP2pOverlapWorkerSymbol =
    "shelf_gpu_mcu_p2p_overlap_worker";
inline constexpr const char* kGpuMcuP2pTp2FusedPlainSymbol =
    "shelf_gpu_mcu_p2p_tp2_fused_plain";
inline constexpr const char* kGpuMcuP2pTp2FusedResidualSymbol =
    "shelf_gpu_mcu_p2p_tp2_fused_residual";
inline constexpr const char* kGpuMcuP2pTp2FusedHyperSymbol =
    "shelf_gpu_mcu_p2p_tp2_fused_hyper";
inline constexpr const char* kGpuMcuP2pTp2FusedHyperRmsNormSymbol =
    "shelf_gpu_mcu_p2p_tp2_fused_hyper_rmsnorm";

GpuMcuWorkerImage gpu_mcu_p2p_allreduce_image();

class GpuMcuP2pRing {
public:
    GpuMcuP2pRing() = default;
    ~GpuMcuP2pRing() noexcept { (void)shutdown(); }

    GpuMcuP2pRing(const GpuMcuP2pRing&) = delete;
    GpuMcuP2pRing& operator=(const GpuMcuP2pRing&) = delete;

    GpuMcuP2pRing(GpuMcuP2pRing&& other) noexcept { move_from(other); }
    GpuMcuP2pRing& operator=(GpuMcuP2pRing&& other) noexcept {
        if (this != &other) {
            (void)shutdown();
            move_from(other);
        }
        return *this;
    }

    static Result<GpuMcuP2pRing> create(
        const std::vector<int>& devices,
        std::size_t slot_bytes = kMcuP2pMaxSlotBytes,
        uint32_t buffer_slots = kMcuP2pDefaultSlots,
        uint32_t control_wgps = 1u);

    bool valid() const noexcept { return tp_ranks_ != 0u; }
    uint32_t tp_ranks() const noexcept { return tp_ranks_; }
    uint32_t buffer_slots() const noexcept { return buffer_slots_; }
    std::size_t slot_stride_bytes() const noexcept { return slot_stride_bytes_; }
    std::size_t comm_buf_bytes() const noexcept { return comm_buf_bytes_; }

    int device(uint32_t rank) const noexcept {
        return rank < tp_ranks_ ? devices_[rank] : -1;
    }

    const GpuMcuCuPartition& partition(uint32_t rank) const noexcept {
        return partitions_[rank];
    }

    void* comm_buf(uint32_t rank) const noexcept {
        return rank < tp_ranks_ ? comm_bufs_[rank] : nullptr;
    }

    McuP2pRankControl* ctrl(uint32_t rank) const noexcept {
        return rank < tp_ranks_ ? ctrls_[rank] : nullptr;
    }

    McuP2pAllReduceArgs make_allreduce_args(
        uint32_t rank,
        const void* local_src,
        void* local_dst,
        uint32_t element_count,
        McuP2pDType dtype,
        uint32_t num_rounds,
        uint32_t start_epoch32 = 0u,
        uint32_t timeout_poll_limit = kMcuP2pDefaultTimeoutPolls,
        uint32_t epoch_bits = 32u,
        uint64_t start_epoch64 = 0ull) const noexcept;

    McuP2pPlanSpec build_plan_spec(
        uint32_t rank,
        uint64_t local_branch_base,
        uint64_t local_branch_bytes,
        uint64_t barrier_epochs,
        bool overlap_enabled,
        uint32_t timeout_poll_limit = kMcuP2pDefaultTimeoutPolls,
        uint32_t epoch_bits = 32u) const noexcept;

    Status reset_controls(uint32_t initial_epoch32 = 0u, uint64_t initial_epoch64 = 0ull);
    Status request_daemon_stop(uint32_t rank) noexcept;
    Status trigger_host_abort(uint32_t rank) noexcept;
    Result<McuP2pRankControl> read_control(uint32_t rank) const;

    Status shutdown() noexcept;

private:
    Status synchronize_ranks() const noexcept;
    void move_from(GpuMcuP2pRing& other) noexcept;

    uint32_t tp_ranks_ = 0u;
    uint32_t buffer_slots_ = 0u;
    std::size_t slot_stride_bytes_ = 0u;
    std::size_t comm_buf_bytes_ = 0u;
    std::array<int, kMcuP2pMaxRanks> devices_{-1, -1, -1, -1};
    std::array<void*, kMcuP2pMaxRanks> comm_bufs_{nullptr, nullptr, nullptr, nullptr};
    std::array<McuP2pRankControl*, kMcuP2pMaxRanks> ctrls_{nullptr, nullptr, nullptr, nullptr};
    std::array<GpuMcuCuPartition, kMcuP2pMaxRanks> partitions_{};
};

Status launch_mcu_p2p_allreduce_burst(const McuP2pAllReduceArgs& args, hipStream_t stream);
Status launch_mcu_p2p_persistent_daemon(const McuP2pAllReduceArgs& args, hipStream_t stream);
Status launch_mcu_p2p_overlap_worker(
    const McuP2pOverlapWorkerArgs& args, uint32_t worker_blocks, hipStream_t stream);
Status launch_mcu_p2p_tp2_fused_bf16(const McuP2pTp2FusedArgs& args, hipStream_t stream);

}
