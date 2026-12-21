#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace shelf::runtime {

class AbortableBarrier {
public:
    explicit AbortableBarrier(std::uint32_t participants = 1u) noexcept
        : participants_(participants > 0u ? participants : 1u) {}

    bool arrive_and_wait() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        if (aborted_) return false;
        const std::uint64_t gen = generation_;
        if (++waiting_ == participants_) {
            waiting_ = 0u;
            ++generation_;
            cv_.notify_all();
            return true;
        }
        cv_.wait(lk, [&]() { return aborted_ || generation_ != gen; });
        return !aborted_;
    }

    void abort() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        aborted_ = true;
        cv_.notify_all();
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        waiting_ = 0u;
        ++generation_;
        aborted_ = false;
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::uint32_t participants_ = 1u;
    std::uint32_t waiting_ = 0u;
    std::uint64_t generation_ = 0u;
    bool aborted_ = false;
};

enum class ReduceTransport : std::uint8_t {
    Push = 0u,
    Peer = 1u,
    Host = 2u,
};

inline constexpr ReduceTransport select_reduce_transport(
    bool push, bool source_access, bool destination_access) noexcept {
    return push ? (source_access ? ReduceTransport::Push : ReduceTransport::Host)
                : (destination_access ? ReduceTransport::Peer : ReduceTransport::Host);
}

}
