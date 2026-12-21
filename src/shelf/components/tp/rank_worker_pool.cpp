#include <shelf/components/tp/rank_worker_pool.h>

#include <hip/hip_runtime_api.h>

#include <exception>
#include <utility>

namespace shelf::runtime {

namespace {

Status invoke_rank_safe(const std::function<Status(std::uint32_t)>& fn, std::uint32_t rank) {
    try {
        return fn(rank);
    } catch (const std::exception& e) {
        const char* what = (e.what() != nullptr && *e.what() != '\0')
                               ? e.what()
                               : "TP rank threw an exception";
        return Status::invalid_state(what, __FILE__, __LINE__);
    } catch (...) {
        return Status::invalid_state("TP rank threw an unknown exception", __FILE__, __LINE__);
    }
}

}

RankWorkerPool::RankWorkerPool(std::span<const int> physical_devices,
                               std::function<void()> on_abort,
                               bool set_hip_device) {
    init(physical_devices, std::move(on_abort), set_hip_device);
}

RankWorkerPool::~RankWorkerPool() {
    shutdown();
}

void RankWorkerPool::init(std::span<const int> physical_devices,
                          std::function<void()> on_abort,
                          bool set_hip_device) {
    shutdown();
    devices_.assign(physical_devices.begin(), physical_devices.end());
    rank_count_ = devices_.empty() ? 1u : static_cast<std::uint32_t>(devices_.size());
    set_hip_device_ = set_hip_device;
    on_abort_ = std::move(on_abort);
    barrier_ = std::make_unique<AbortableBarrier>(rank_count_);
    rank_status_.assign(rank_count_, Status::make_ok());
    stop_ = false;
    epoch_ = 0u;
    remaining_ = 0u;
    current_fn_ = nullptr;
    if (rank_count_ > 1u) {
        workers_.reserve(rank_count_ - 1u);
        try {
            for (std::uint32_t r = 1u; r < rank_count_; ++r) {
                workers_.emplace_back([this, r]() { worker_loop(r); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }
}

void RankWorkerPool::shutdown() noexcept {
    if (workers_.empty()) return;
    if (barrier_) barrier_->abort();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    ready_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
}

bool RankWorkerPool::host_barrier_wait() noexcept {
    if (rank_count_ <= 1u || !barrier_) return true;
    return barrier_->arrive_and_wait();
}

void RankWorkerPool::abort_barrier() noexcept {
    if (barrier_) barrier_->abort();
}

void RankWorkerPool::reset_barrier() noexcept {
    if (barrier_) barrier_->reset();
}

void RankWorkerPool::worker_loop(std::uint32_t rank) {
    std::uint64_t seen = 0u;
    while (true) {
        std::unique_lock<std::mutex> lk(mu_);
        ready_cv_.wait(lk, [&]() { return stop_ || epoch_ != seen; });
        if (stop_) return;
        seen = epoch_;
        const auto* fn = current_fn_;
        lk.unlock();

        Status st = Status::make_ok();
        if (set_hip_device_ && rank < devices_.size()) {
            const hipError_t err = hipSetDevice(devices_[rank]);
            if (err != hipSuccess) {
                st = Status::hip_error("worker hipSetDevice failed",
                                       hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        if (st.ok()) {
            st = invoke_rank_safe(*fn, rank);
        }
        rank_status_[rank] = st;
        if (!st.ok()) {
            if (on_abort_) on_abort_();
            if (barrier_) barrier_->abort();
        }

        lk.lock();
        if (--remaining_ == 0u) {
            done_cv_.notify_one();
        }
    }
}

Status RankWorkerPool::run(const std::function<Status(std::uint32_t)>& fn) {
    if (rank_count_ <= 1u) {
        if (set_hip_device_ && !devices_.empty()) {
            const hipError_t err = hipSetDevice(devices_[0]);
            if (err != hipSuccess) {
                return Status::hip_error("hipSetDevice failed",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        return invoke_rank_safe(fn, 0u);
    }

    if (barrier_) barrier_->reset();
    for (std::uint32_t r = 0u; r < rank_count_; ++r) {
        rank_status_[r] = Status::make_ok();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        current_fn_ = &fn;
        remaining_ = rank_count_ - 1u;
        ++epoch_;
    }
    ready_cv_.notify_all();

    Status st0 = Status::make_ok();
    if (set_hip_device_ && !devices_.empty()) {
        const hipError_t err = hipSetDevice(devices_[0]);
        if (err != hipSuccess) {
            st0 = Status::hip_error("rank 0 hipSetDevice failed",
                                    hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    if (st0.ok()) {
        st0 = invoke_rank_safe(fn, 0u);
    }
    rank_status_[0] = st0;
    if (!st0.ok()) {
        if (on_abort_) on_abort_();
        if (barrier_) barrier_->abort();
    }

    {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&]() { return remaining_ == 0u; });
        current_fn_ = nullptr;
    }

    for (std::uint32_t r = 0u; r < rank_count_; ++r) {
        if (!rank_status_[r].ok()) return rank_status_[r];
    }
    return Status::make_ok();
}

}
