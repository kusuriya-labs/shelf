#pragma once

#include <shelf/models/hy4_flash/ops.h>
#include <array>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace shelf::hy4 {
class TpTeam {
  public:
    explicit TpTeam(Residency &gpu) : gpu(gpu) {
        if (gpu.tp_size == 1)
            return;
        workers.reserve(gpu.ranks - 1);
        try {
            for (int rank = 1; rank < gpu.ranks; ++rank)
                workers.emplace_back([this, rank] { worker(rank); });
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~TpTeam() { shutdown(); }

    void run(const std::function<void(int)> &fn) {
        if (workers.empty()) {
            checked(hipSetDevice(gpu.physical[0]));
            fn(0);
            return;
        }
        gpu.reset_collectives();
        gpu.capture_barrier->reset();
        for (auto &error : errors)
            error.message[0] = 0;
        {
            std::lock_guard lock(mutex);
            current = &fn;
            remaining = workers.size();
            ++epoch;
        }
        ready.notify_all();
        try {
            checked(hipSetDevice(gpu.physical[0]));
            fn(0);
        } catch (const CollectiveAborted &) {
            abort();
            wait();
            report_worker_error();
            throw;
        } catch (...) {
            abort();
            wait();
            throw;
        }
        wait();
        report_worker_error();
    }

  private:
    Residency &gpu;
    std::vector<std::thread> workers;
    std::array<WorkerError, 4> errors;
    std::mutex mutex;
    std::condition_variable ready, done;
    size_t epoch = 0, remaining = 0;
    bool stop = false;
    const std::function<void(int)> *current = nullptr;

    void shutdown() {
        if (workers.empty())
            return;
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        ready.notify_all();
        for (auto &thread : workers)
            thread.join();
    }

    void abort() {
        gpu.abort_collectives();
        gpu.capture_barrier->abort();
    }

    void wait() {
        std::unique_lock lock(mutex);
        done.wait(lock, [&] { return remaining == 0; });
        current = nullptr;
    }

    void report_worker_error() const {
        for (int rank = 1; rank < gpu.ranks; ++rank)
            if (errors[rank].message[0])
                throw std::runtime_error("rank " + std::to_string(rank) + ": " + errors[rank].message);
    }

    void worker(int rank) {
        size_t seen = 0;
        for (;;) {
            std::unique_lock lock(mutex);
            ready.wait(lock, [&] { return stop || epoch != seen; });
            if (stop)
                return;
            seen = epoch;
            lock.unlock();
            try {
                checked(hipSetDevice(gpu.physical[rank]));
                (*current)(rank);
            } catch (const CollectiveAborted &) {
                abort();
            } catch (...) {
                errors[rank].capture();
                abort();
            }
            lock.lock();
            if (--remaining == 0)
                done.notify_one();
        }
    }
};
}
