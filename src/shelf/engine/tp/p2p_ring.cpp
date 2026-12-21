#include <shelf/engine/tp/p2p_ring.h>

#include <hip/hip_runtime.h>

#include <cstdio>
#include <exception>
#include <utility>

namespace shelf::engine::tp {

namespace {

struct WorkerErrorMessage {
    char text[512]{};

    void capture() noexcept {
        try {
            throw;
        } catch (const std::exception& e) {
            std::snprintf(
                text, sizeof(text), "%s",
                (e.what() != nullptr && e.what()[0] != '\0') ? e.what() : "worker exception");
        } catch (...) {
            std::snprintf(text, sizeof(text), "unknown worker exception");
        }
    }
};

}

P2pRingGroup::~P2pRingGroup() noexcept {
    (void)shutdown();
}

Status P2pRingGroup::init(const P2pRingConfig& config) {
    if (config.devices.empty() || config.devices.size() > kMaxTpRanks) {
        return Status::invalid_argument(
            "P2pRingGroup devices count must be in [1, 4]", __FILE__, __LINE__);
    }
    if (config.ring_slots == 0u || (config.ring_slots & (config.ring_slots - 1u)) != 0u) {
        return Status::invalid_argument(
            "P2pRingGroup ring_slots must be a power of 2", __FILE__, __LINE__);
    }
    if (config.max_barriers == 0u) {
        return Status::invalid_argument(
            "P2pRingGroup max_barriers must be > 0", __FILE__, __LINE__);
    }

    (void)shutdown();
    devices_ = config.devices;
    world_size_ = static_cast<std::uint32_t>(devices_.size());
    ring_slots_ = config.ring_slots;
    max_barriers_ = config.max_barriers;
    bind_hip_device_ = config.bind_hip_device;
    on_abort_ = config.on_abort;
    __atomic_store_n(&local_abort_word_, 0u, __ATOMIC_RELEASE);
    reset_all_cursors();

    if (world_size_ > 1u) {
        pool_.init(
            devices_,
            [this]() {
                abort();
            },
            bind_hip_device_);
    }
    initialized_ = true;
    return Status::make_ok();
}

Status P2pRingGroup::shutdown() noexcept {
    if (initialized_) {
        if (world_size_ > 1u) {
            pool_.shutdown();
        }
        initialized_ = false;
    }
    devices_.clear();
    world_size_ = 1u;
    abort_word_ = nullptr;
    on_abort_ = nullptr;
    reset_all_cursors();
    return Status::make_ok();
}

void P2pRingGroup::reset_cursors(std::uint32_t rank) noexcept {
    if (rank < kMaxTpRanks) {
        ring_cursor_[rank] = 0u;
        barrier_cursor_[rank] = 0u;
    }
}

void P2pRingGroup::reset_all_cursors() noexcept {
    ring_cursor_.fill(0u);
    barrier_cursor_.fill(0u);
}

std::uint32_t P2pRingGroup::next_ring_slot(std::uint32_t rank) noexcept {
    if (rank >= kMaxTpRanks) {
        return 0u;
    }
    const std::uint32_t slot = ring_cursor_[rank] & (ring_slots_ - 1u);
    ++ring_cursor_[rank];
    return slot;
}

std::uint32_t P2pRingGroup::next_barrier_id(std::uint32_t rank) noexcept {
    return next_barrier_ids(rank, 1u);
}

std::uint32_t P2pRingGroup::next_barrier_ids(std::uint32_t rank, std::uint32_t count) noexcept {
    if (rank >= kMaxTpRanks) {
        return 0u;
    }
    const std::uint32_t id = barrier_cursor_[rank] % max_barriers_;
    barrier_cursor_[rank] += count;
    return id;
}

std::uint32_t P2pRingGroup::barrier_cursor(std::uint32_t rank) const noexcept {
    return rank < kMaxTpRanks ? barrier_cursor_[rank] : 0u;
}

std::uint32_t P2pRingGroup::ring_cursor(std::uint32_t rank) const noexcept {
    return rank < kMaxTpRanks ? ring_cursor_[rank] : 0u;
}

void P2pRingGroup::abort() noexcept {
    std::uint32_t* target = abort_word_ != nullptr ? abort_word_ : &local_abort_word_;
    std::uint32_t expected = 0u;
    __atomic_compare_exchange_n(
        target, &expected, 1u, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    if (on_abort_) {
        on_abort_();
    }
}

bool P2pRingGroup::is_aborted() const noexcept {
    return abort_flag_value() != 0u;
}

std::uint32_t P2pRingGroup::abort_flag_value() const noexcept {
    const std::uint32_t* target = abort_word_ != nullptr ? abort_word_ : &local_abort_word_;
    return __atomic_load_n(target, __ATOMIC_ACQUIRE);
}

bool P2pRingGroup::host_barrier_wait() noexcept {
    if (world_size_ <= 1u) {
        return true;
    }
    return pool_.host_barrier_wait();
}

Status P2pRingGroup::run(const std::function<Status(std::uint32_t)>& fn) {
    if (!initialized_) {
        return Status::invalid_state("P2pRingGroup is not initialized", __FILE__, __LINE__);
    }
    if (world_size_ <= 1u) {
        if (bind_hip_device_ && !devices_.empty()) {
            const hipError_t err = hipSetDevice(devices_[0]);
            if (err != hipSuccess) {
                return Status::hip_error(
                    "P2pRingGroup::run hipSetDevice", hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        return fn(0u);
    }
    return pool_.run(fn);
}

void P2pRingGroup::run_throwing(
    const std::function<void(int)>& fn,
    const std::function<void()>& on_reset,
    const std::function<void()>& on_abort_local) {
    if (!initialized_) {
        throw std::runtime_error("P2pRingGroup is not initialized");
    }
    if (world_size_ <= 1u) {
        if (bind_hip_device_ && !devices_.empty()) {
            const hipError_t err = hipSetDevice(devices_[0]);
            if (err != hipSuccess) {
                throw std::runtime_error(hipGetErrorString(err));
            }
        }
        fn(0);
        return;
    }
    if (on_reset) {
        on_reset();
    }
    std::array<WorkerErrorMessage, kMaxTpRanks> errors{};
    std::exception_ptr rank0_exception;
    bool rank0_aborted = false;

    auto trigger_abort = [&]() {
        abort();
        if (on_abort_local) {
            on_abort_local();
        }
    };

    (void)pool_.run([&](std::uint32_t rank) {
        try {
            fn(static_cast<int>(rank));
            return Status::make_ok();
        } catch (const CollectiveAborted&) {
            if (rank == 0u) {
                rank0_exception = std::current_exception();
                rank0_aborted = true;
            }
            trigger_abort();
            return Status::invalid_state("collective aborted", __FILE__, __LINE__);
        } catch (...) {
            if (rank == 0u) {
                rank0_exception = std::current_exception();
            } else if (rank < kMaxTpRanks) {
                errors[rank].capture();
            }
            trigger_abort();
            return Status::invalid_state("rank failed", __FILE__, __LINE__);
        }
    });

    auto report_worker_error = [&]() {
        for (std::uint32_t r = 1u; r < world_size_; ++r) {
            if (errors[r].text[0] != '\0') {
                throw std::runtime_error(
                    "rank " + std::to_string(r) + ": " + std::string(errors[r].text));
            }
        }
    };

    if (rank0_exception) {
        if (rank0_aborted) {
            report_worker_error();
        }
        std::rethrow_exception(rank0_exception);
    }
    report_worker_error();
}

}
