#pragma once

#include <shelf/core/status.h>
#include <shelf/components/tp/abortable_barrier.h>

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace shelf::runtime {

inline constexpr std::uint32_t kRankWorkerPoolMaxRanks = 4u;

class RankWorkerPool {
public:
    RankWorkerPool() = default;
    RankWorkerPool(std::span<const int> physical_devices,
                   std::function<void()> on_abort = {},
                   bool set_hip_device = true);
    ~RankWorkerPool();

    RankWorkerPool(const RankWorkerPool&) = delete;
    RankWorkerPool& operator=(const RankWorkerPool&) = delete;

    void init(std::span<const int> physical_devices,
              std::function<void()> on_abort = {},
              bool set_hip_device = true);
    void shutdown() noexcept;

    Status run(const std::function<Status(std::uint32_t)>& fn);
    bool host_barrier_wait() noexcept;
    void abort_barrier() noexcept;
    void reset_barrier() noexcept;

    std::uint32_t rank_count() const noexcept { return rank_count_; }

private:
    void worker_loop(std::uint32_t rank);

    std::vector<int> devices_;
    std::uint32_t rank_count_ = 1u;
    bool set_hip_device_ = true;
    std::function<void()> on_abort_;
    std::unique_ptr<AbortableBarrier> barrier_;
    std::vector<std::thread> workers_;
    std::vector<Status> rank_status_;

    std::mutex mu_;
    std::condition_variable ready_cv_;
    std::condition_variable done_cv_;
    std::uint64_t epoch_ = 0u;
    std::uint32_t remaining_ = 0u;
    bool stop_ = false;
    const std::function<Status(std::uint32_t)>* current_fn_ = nullptr;
};

class CollectiveFatalState {
public:
    bool observe(const Status& status, bool p2p_aborted,
                 const char* default_abort_msg = "P2P team aborted") {
        if (!fatal_) {
            const bool msg_abort = !status.ok() && is_p2p_abort_text(status.message());
            if (!p2p_aborted && !msg_abort) return false;
            fatal_ = true;
            message_ = status.ok() ? std::string(default_abort_msg) : status.message();
            if (p2p_aborted && !is_p2p_abort_text(message_)) {
                message_ += "; ";
                message_ += default_abort_msg;
            }
        }
        return true;
    }

    static bool is_p2p_abort_text(const std::string& message) noexcept {
        return message.find("P2P team aborted") != std::string::npos ||
               message.find("P2P barrier timed out") != std::string::npos;
    }

    bool fatal() const noexcept { return fatal_; }
    const std::string& message() const noexcept { return message_; }

private:
    bool fatal_ = false;
    std::string message_;
};

}
