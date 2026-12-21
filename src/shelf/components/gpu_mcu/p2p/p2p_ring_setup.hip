#include <shelf/components/gpu_mcu/p2p/p2p_allreduce_mcu.h>

#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>

#include <shelf_gpu_mcu_p2p_allreduce_mcu_hsaco.inc>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <utility>

namespace shelf::runtime::gpu_mcu {

namespace {

std::size_t align_up_64(std::size_t v) noexcept {
    return (v + 63u) & ~std::size_t{63u};
}

uint64_t epoch_half_modulus(uint32_t bits) noexcept {
    if (bits == 32u) return static_cast<uint64_t>(kMcuP2pGenWrapHalf32);
    if (bits == 64u) return kMcuP2pGenWrapHalf64;
    return 0ull;
}

}

bool mcu_p2p_tp2_opt_in_enabled() noexcept {
    const char* env = std::getenv("SHELF_MCU_TP_P2P");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

GpuMcuWorkerImage gpu_mcu_p2p_allreduce_image() {
    return GpuMcuWorkerImage{
        reinterpret_cast<const unsigned char*>(shelf_gpu_mcu_p2p_allreduce_mcu_hsaco),
        shelf_gpu_mcu_p2p_allreduce_mcu_hsaco_len,
    };
}

Status validate_mcu_p2p_plan_spec(const McuP2pPlanSpec& spec) {
    if (!mcu_p2p_valid_tp_ranks(spec.tp_ranks)) {
        return Status::invalid_argument("tp_ranks must be 2 or 4 for 0-Host P2P",
                                        __FILE__, __LINE__);
    }
    if (spec.epoch_bits != 32u && spec.epoch_bits != 64u) {
        return Status::invalid_argument("epoch_bits must be 32 or 64",
                                        __FILE__, __LINE__);
    }
    const uint64_t half_mod = epoch_half_modulus(spec.epoch_bits);
    if (spec.barrier_epochs == 0ull || spec.barrier_epochs >= half_mod) {
        return Status::invalid_argument("barrier_epochs out of wrap window",
                                        __FILE__, __LINE__);
    }
    const uint32_t min_slots = spec.overlap_enabled ? 2u : 1u;
    if (spec.p2p_buffer_slots < min_slots) {
        return Status::invalid_argument("p2p_buffer_slots below minimum required",
                                        __FILE__, __LINE__);
    }
    if (spec.local_branch_buf_bytes == 0ull || spec.p2p_comm_buf_bytes == 0ull) {
        return Status::invalid_argument("local_branch_buf_bytes and p2p_comm_buf_bytes must be > 0",
                                        __FILE__, __LINE__);
    }
    if (static_cast<uint64_t>(spec.p2p_buffer_slots) > spec.p2p_comm_buf_bytes) {
        return Status::invalid_argument("p2p_buffer_slots exceeds p2p_comm_buf_bytes",
                                        __FILE__, __LINE__);
    }
    if (mcu_p2p_region_overflows(spec.local_branch_buf_base, spec.local_branch_buf_bytes) ||
        mcu_p2p_region_overflows(spec.p2p_comm_buf_base, spec.p2p_comm_buf_bytes)) {
        return Status::invalid_argument("buffer region overflows 64-bit address space",
                                        __FILE__, __LINE__);
    }
    if (!mcu_p2p_regions_disjoint(spec.local_branch_buf_base, spec.local_branch_buf_bytes,
                                  spec.p2p_comm_buf_base, spec.p2p_comm_buf_bytes)) {
        return Status::invalid_argument("local_branch_buf and p2p_comm_buf overlap",
                                        __FILE__, __LINE__);
    }
    if (spec.timeout_poll_limit == 0u) {
        return Status::invalid_argument("timeout_poll_limit must be >= 1",
                                        __FILE__, __LINE__);
    }
    uint32_t seen_mask = 0u;
    for (uint32_t i = 0u; i < spec.tp_ranks; ++i) {
        const uint32_t rid = spec.rank_ids[i];
        if (rid >= spec.tp_ranks) {
            return Status::invalid_argument("rank_id out of range", __FILE__, __LINE__);
        }
        const uint32_t bit = 1u << rid;
        if ((seen_mask & bit) != 0u) {
            return Status::invalid_argument("duplicate rank_id", __FILE__, __LINE__);
        }
        seen_mask |= bit;
    }
    return Status::make_ok();
}

std::string mcu_p2p_plan_spec_to_json(const McuP2pPlanSpec& spec) {
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"tp_ranks\": " << spec.tp_ranks << ",\n";
    oss << "  \"epoch_bits\": " << spec.epoch_bits << ",\n";
    oss << "  \"barrier_epochs\": " << spec.barrier_epochs << ",\n";
    oss << "  \"p2p_buffer_slots\": " << spec.p2p_buffer_slots << ",\n";
    oss << "  \"overlap_enabled\": " << (spec.overlap_enabled ? "true" : "false") << ",\n";
    oss << "  \"local_branch_buf_base\": " << spec.local_branch_buf_base << ",\n";
    oss << "  \"local_branch_buf_bytes\": " << spec.local_branch_buf_bytes << ",\n";
    oss << "  \"p2p_comm_buf_base\": " << spec.p2p_comm_buf_base << ",\n";
    oss << "  \"p2p_comm_buf_bytes\": " << spec.p2p_comm_buf_bytes << ",\n";
    oss << "  \"timeout_poll_limit\": " << spec.timeout_poll_limit << ",\n";
    oss << "  \"rank_ids\": [";
    for (uint32_t i = 0u; i < spec.tp_ranks && i < kMcuP2pMaxRanks; ++i) {
        if (i > 0u) oss << ", ";
        oss << spec.rank_ids[i];
    }
    oss << "]\n";
    oss << "}\n";
    return oss.str();
}

void GpuMcuP2pRing::move_from(GpuMcuP2pRing& other) noexcept {
    tp_ranks_ = std::exchange(other.tp_ranks_, 0u);
    buffer_slots_ = std::exchange(other.buffer_slots_, 0u);
    slot_stride_bytes_ = std::exchange(other.slot_stride_bytes_, 0u);
    comm_buf_bytes_ = std::exchange(other.comm_buf_bytes_, 0u);
    devices_ = std::exchange(other.devices_, std::array<int, kMcuP2pMaxRanks>{-1, -1, -1, -1});
    comm_bufs_ = std::exchange(other.comm_bufs_,
                               std::array<void*, kMcuP2pMaxRanks>{nullptr, nullptr, nullptr, nullptr});
    ctrls_ = std::exchange(other.ctrls_,
                           std::array<McuP2pRankControl*, kMcuP2pMaxRanks>{nullptr, nullptr, nullptr, nullptr});
    partitions_ = std::move(other.partitions_);
}

Result<GpuMcuP2pRing> GpuMcuP2pRing::create(
    const std::vector<int>& devices,
    std::size_t slot_bytes,
    uint32_t buffer_slots,
    uint32_t control_wgps) {
    const uint32_t ranks = static_cast<uint32_t>(devices.size());
    if (!mcu_p2p_valid_tp_ranks(ranks)) {
        return Status::invalid_argument("GpuMcuP2pRing requires 2 or 4 devices",
                                        __FILE__, __LINE__);
    }
    if (buffer_slots < 2u || (buffer_slots & (buffer_slots - 1u)) != 0u ||
        slot_bytes == 0u || slot_bytes > UINT32_MAX - 63u ||
        align_up_64(slot_bytes) > SIZE_MAX / buffer_slots / ranks || control_wgps == 0u) {
        return Status::invalid_argument("invalid GpuMcuP2pRing buffer or WGP parameters",
                                        __FILE__, __LINE__);
    }
    for (uint32_t i = 0u; i < ranks; ++i) {
        if (devices[i] < 0) {
            return Status::invalid_argument("negative device index", __FILE__, __LINE__);
        }
        for (uint32_t j = i + 1u; j < ranks; ++j) {
            if (devices[i] == devices[j]) {
                return Status::invalid_argument("duplicate device in P2P ring",
                                                __FILE__, __LINE__);
            }
        }
    }

    for (uint32_t i = 0u; i < ranks; ++i) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[i]);
        if (!scope.ok()) return scope.status();
        for (uint32_t j = 0u; j < ranks; ++j) {
            if (i == j) continue;
            int can_access = 0;
            hipError_t err = hipDeviceCanAccessPeer(&can_access, devices[i], devices[j]);
            if (err != hipSuccess) {
                return Status::hip_error("hipDeviceCanAccessPeer", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
            if (can_access == 0) {
                return Status::unsupported("bidirectional P2P access unavailable between devices",
                                           __FILE__, __LINE__);
            }
            err = hipDeviceEnablePeerAccess(devices[j], 0u);
            if (err != hipSuccess && err != hipErrorPeerAccessAlreadyEnabled) {
                return Status::hip_error("hipDeviceEnablePeerAccess", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
            if (err == hipErrorPeerAccessAlreadyEnabled) {
                shelf::gpu::discard_cleanup_result(hipGetLastError());
            }
        }
    }

    GpuMcuP2pRing ring;
    ring.tp_ranks_ = ranks;
    ring.buffer_slots_ = buffer_slots;
    ring.slot_stride_bytes_ = align_up_64(slot_bytes);
    ring.comm_buf_bytes_ =
        static_cast<std::size_t>(buffer_slots) * static_cast<std::size_t>(ranks) *
        ring.slot_stride_bytes_;

    for (uint32_t r = 0u; r < ranks; ++r) {
        ring.devices_[r] = devices[r];
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        if (!scope.ok()) {
            (void)ring.shutdown();
            return scope.status();
        }
        auto part = GpuMcuCuPartition::create(devices[r], control_wgps);
        if (!part.ok()) {
            (void)ring.shutdown();
            return part.status();
        }
        ring.partitions_[r] = part.release();

        hipError_t err = hipExtMallocWithFlags(
            &ring.comm_bufs_[r], ring.comm_buf_bytes_, hipDeviceMallocFinegrained);
        if (err != hipSuccess) {
            (void)ring.shutdown();
            return Status::hip_error("hipExtMallocWithFlags(p2p comm buf)",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        err = hipMemset(ring.comm_bufs_[r], 0, ring.comm_buf_bytes_);
        if (err != hipSuccess) {
            (void)ring.shutdown();
            return Status::hip_error("hipMemset(p2p comm buf)",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }

        void* ctrl_ptr = nullptr;
        err = hipExtMallocWithFlags(
            &ctrl_ptr, sizeof(McuP2pRankControl), hipDeviceMallocFinegrained);
        if (err != hipSuccess) {
            (void)ring.shutdown();
            return Status::hip_error("hipExtMallocWithFlags(p2p ctrl)",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        ring.ctrls_[r] = static_cast<McuP2pRankControl*>(ctrl_ptr);
        err = hipMemset(ring.ctrls_[r], 0, sizeof(McuP2pRankControl));
        if (err == hipSuccess) {
            err = hipDeviceSynchronize();
        }
        if (err != hipSuccess) {
            (void)ring.shutdown();
            return Status::hip_error("hipMemset(p2p ctrl)",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
    }

    return ring;
}

McuP2pAllReduceArgs GpuMcuP2pRing::make_allreduce_args(
    uint32_t rank,
    const void* local_src,
    void* local_dst,
    uint32_t element_count,
    McuP2pDType dtype,
    uint32_t num_rounds,
    uint32_t start_epoch32,
    uint32_t timeout_poll_limit,
    uint32_t epoch_bits,
    uint64_t start_epoch64) const noexcept {
    McuP2pAllReduceArgs args{};
    args.self_rank = rank;
    args.tp_ranks = tp_ranks_;
    args.buffer_slots = buffer_slots_;
    args.dtype = static_cast<uint32_t>(dtype);
    args.element_count = element_count;
    args.num_rounds = num_rounds;
    args.start_epoch32 = start_epoch32;
    args.timeout_poll_limit = timeout_poll_limit;
    args.slot_stride_bytes = static_cast<uint32_t>(slot_stride_bytes_);
    args.epoch_bits = epoch_bits;
    args.start_epoch64 = start_epoch64;
    args.local_src = local_src;
    args.local_dst = local_dst;
    if (rank < tp_ranks_) {
        args.my_comm_buf = comm_bufs_[rank];
        args.my_ctrl = ctrls_[rank];
    }
    for (uint32_t r = 0u; r < tp_ranks_ && r < kMcuP2pMaxRanks; ++r) {
        args.peer_comm_buf[r] = comm_bufs_[r];
        args.peer_ctrl[r] = ctrls_[r];
    }
    return args;
}

McuP2pPlanSpec GpuMcuP2pRing::build_plan_spec(
    uint32_t rank,
    uint64_t local_branch_base,
    uint64_t local_branch_bytes,
    uint64_t barrier_epochs,
    bool overlap_enabled,
    uint32_t timeout_poll_limit,
    uint32_t epoch_bits) const noexcept {
    McuP2pPlanSpec spec{};
    spec.tp_ranks = tp_ranks_;
    spec.epoch_bits = epoch_bits;
    spec.barrier_epochs = barrier_epochs;
    spec.p2p_buffer_slots = buffer_slots_;
    spec.overlap_enabled = overlap_enabled;
    spec.local_branch_buf_base = local_branch_base;
    spec.local_branch_buf_bytes = local_branch_bytes;
    spec.p2p_comm_buf_base = rank < tp_ranks_
        ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(comm_bufs_[rank]))
        : 0ull;
    spec.p2p_comm_buf_bytes = rank < tp_ranks_ ? static_cast<uint64_t>(comm_buf_bytes_) : 0ull;
    spec.timeout_poll_limit = timeout_poll_limit;
    for (uint32_t r = 0u; r < tp_ranks_ && r < kMcuP2pMaxRanks; ++r) {
        spec.rank_ids[r] = r;
    }
    return spec;
}

Status GpuMcuP2pRing::reset_controls(uint32_t initial_epoch32, uint64_t initial_epoch64) {
    if (!valid()) {
        return Status::invalid_state("GpuMcuP2pRing not initialized", __FILE__, __LINE__);
    }
    const Status drained = synchronize_ranks();
    if (!drained.ok()) return drained;
    McuP2pRankControl init{};
    for (uint32_t p = 0u; p < kMcuP2pMaxRanks; ++p) {
        init.signal_epoch32[p][0] = initial_epoch32;
        init.signal_epoch64[p][0] = initial_epoch64;
    }
    init.worker_ready_epoch = initial_epoch32;
    init.mcu_reduce_done_epoch = initial_epoch32;
    init.last_epoch32 = initial_epoch32;
    init.last_epoch64 = initial_epoch64;
    for (uint32_t r = 0u; r < tp_ranks_; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        hipError_t err = hipMemcpy(
            ctrls_[r], &init, sizeof(McuP2pRankControl), hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            return Status::hip_error("hipMemcpy(reset p2p ctrl)",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        err = hipMemset(comm_bufs_[r], 0, comm_buf_bytes_);
        if (err != hipSuccess) {
            return Status::hip_error("hipMemset(reset p2p comm buf)",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    for (uint32_t r = 0u; r < tp_ranks_; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        hipError_t err = hipDeviceSynchronize();
        if (err != hipSuccess) {
            return Status::hip_error("hipDeviceSynchronize(reset p2p)",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

static Status signal_control(uint32_t* flag) noexcept {
    hipStream_t stream = nullptr;
    hipError_t err = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
    if (err == hipSuccess) {
        const uint32_t one = 1u;
        err = hipMemcpyAsync(flag, &one, sizeof(one), hipMemcpyHostToDevice, stream);
        if (err == hipSuccess) err = hipStreamSynchronize(stream);
        const hipError_t released = hipStreamDestroy(stream);
        if (err == hipSuccess) err = released;
    }
    if (err != hipSuccess) {
        return Status::hip_error("P2P control signal", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status GpuMcuP2pRing::request_daemon_stop(uint32_t rank) noexcept {
    if (!valid() || rank >= tp_ranks_ || ctrls_[rank] == nullptr) {
        return Status::invalid_argument("invalid rank for daemon stop", __FILE__, __LINE__);
    }
    auto scope = shelf::gpu::ScopedDevice::create(devices_[rank]);
    if (!scope.ok()) return scope.status();
    return signal_control(&ctrls_[rank]->mcu_stop_flag);
}

Status GpuMcuP2pRing::trigger_host_abort(uint32_t rank) noexcept {
    if (!valid() || rank >= tp_ranks_ || ctrls_[rank] == nullptr) {
        return Status::invalid_argument("invalid rank for host abort", __FILE__, __LINE__);
    }
    auto scope = shelf::gpu::ScopedDevice::create(devices_[rank]);
    if (!scope.ok()) return scope.status();
    return signal_control(&ctrls_[rank]->abort_flag);
}

Result<McuP2pRankControl> GpuMcuP2pRing::read_control(uint32_t rank) const {
    if (!valid() || rank >= tp_ranks_ || ctrls_[rank] == nullptr) {
        return Status::invalid_argument("invalid rank for read_control", __FILE__, __LINE__);
    }
    auto scope = shelf::gpu::ScopedDevice::create(devices_[rank]);
    if (!scope.ok()) return scope.status();
    McuP2pRankControl out{};
    const hipError_t err = hipMemcpy(
        &out, ctrls_[rank], sizeof(McuP2pRankControl), hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
        return Status::hip_error("hipMemcpy(read p2p ctrl)",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    if (out.abort_flag != 0u && out.status == static_cast<uint32_t>(McuP2pStatus::Ok)) {
        out.status = static_cast<uint32_t>(McuP2pStatus::Aborted);
        out.phase = static_cast<uint32_t>(McuP2pRankPhase::Aborted);
    }
    return out;
}

Status GpuMcuP2pRing::synchronize_ranks() const noexcept {
    Status first = Status::make_ok();
    for (uint32_t r = 0u; r < tp_ranks_; ++r) {
        if (devices_[r] < 0) continue;
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) {
            if (first.ok()) first = scope.status();
            continue;
        }
        const hipError_t err = hipDeviceSynchronize();
        if (err != hipSuccess && first.ok()) {
            first = Status::hip_error("P2P rank synchronization", hipGetErrorString(err),
                                      __FILE__, __LINE__);
        }
    }
    return first;
}

Status GpuMcuP2pRing::shutdown() noexcept {
    Status first_err = synchronize_ranks();
    auto record = [&](Status s) {
        if (!s.ok() && first_err.ok()) first_err = std::move(s);
    };
    for (uint32_t r = 0u; r < tp_ranks_; ++r) {
        if (devices_[r] >= 0) {
            auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
            if (scope.ok()) {
                record(partitions_[r].shutdown());
                if (ctrls_[r] != nullptr) {
                    const hipError_t err = hipFree(ctrls_[r]);
                    if (err != hipSuccess) {
                        record(Status::hip_error("hipFree(p2p ctrl)",
                                                 hipGetErrorString(err), __FILE__, __LINE__));
                    }
                    ctrls_[r] = nullptr;
                }
                if (comm_bufs_[r] != nullptr) {
                    const hipError_t err = hipFree(comm_bufs_[r]);
                    if (err != hipSuccess) {
                        record(Status::hip_error("hipFree(p2p comm buf)",
                                                 hipGetErrorString(err), __FILE__, __LINE__));
                    }
                    comm_bufs_[r] = nullptr;
                }
            } else {
                record(scope.status());
            }
        }
        devices_[r] = -1;
    }
    tp_ranks_ = 0u;
    buffer_slots_ = 0u;
    slot_stride_bytes_ = 0u;
    comm_buf_bytes_ = 0u;
    return first_err;
}

}
