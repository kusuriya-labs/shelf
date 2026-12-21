#pragma once

#include <shelf/components/tp/abortable_barrier.h>
#include <shelf/components/tp/rank_worker_pool.h>
#include <shelf/core/status.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace shelf::engine::tp {

inline constexpr std::uint32_t kMaxTpRanks = 4u;

class CollectiveAborted : public std::runtime_error {
 public:
    CollectiveAborted() : std::runtime_error("collective aborted") {}
};

struct WorkerError {
    char message[512]{};

    void capture() noexcept {
        try {
            throw;
        } catch (const std::exception& e) {
            std::snprintf(
                message, sizeof(message), "%s",
                (e.what() != nullptr && e.what()[0] != '\0') ? e.what() : "worker exception");
        } catch (...) {
            std::snprintf(message, sizeof(message), "unknown worker exception");
        }
    }
};

class SyncBarrier {
 public:
    explicit SyncBarrier(int participants)
        : barrier_(participants > 0 ? static_cast<std::uint32_t>(participants) : 1u) {}

    void arrive_and_wait() {
        if (!barrier_.arrive_and_wait()) {
            throw CollectiveAborted();
        }
    }

    void abort() noexcept { barrier_.abort(); }
    void reset() noexcept { barrier_.reset(); }

 private:
    runtime::AbortableBarrier barrier_;
};

enum class ReduceTransport : std::uint8_t {
    push = 0u,
    peer = 1u,
    host = 2u,
};

inline ReduceTransport select_reduce_transport(
    bool push,
    bool source_access,
    bool destination_access) noexcept {
    switch (runtime::select_reduce_transport(push, source_access, destination_access)) {
        case runtime::ReduceTransport::Push:
            return ReduceTransport::push;
        case runtime::ReduceTransport::Peer:
            return ReduceTransport::peer;
        case runtime::ReduceTransport::Host:
            return ReduceTransport::host;
    }
    return ReduceTransport::host;
}

struct P2pRingConfig {
    std::vector<int> devices = {0};
    std::uint32_t ring_slots = 4u;
    std::uint32_t max_barriers = 4096u;
    bool bind_hip_device = true;
    std::function<void()> on_abort;
};

class P2pRingGroup {
 public:
    P2pRingGroup() = default;
    ~P2pRingGroup() noexcept;

    P2pRingGroup(const P2pRingGroup&) = delete;
    P2pRingGroup& operator=(const P2pRingGroup&) = delete;

    Status init(const P2pRingConfig& config);
    Status shutdown() noexcept;

    void bind_abort_word(std::uint32_t* abort_word) noexcept { abort_word_ = abort_word; }
    void reset_cursors(std::uint32_t rank) noexcept;
    void reset_all_cursors() noexcept;

    std::uint32_t next_ring_slot(std::uint32_t rank) noexcept;
    std::uint32_t next_barrier_id(std::uint32_t rank) noexcept;
    std::uint32_t next_barrier_ids(std::uint32_t rank, std::uint32_t count) noexcept;
    std::uint32_t barrier_cursor(std::uint32_t rank) const noexcept;
    std::uint32_t ring_cursor(std::uint32_t rank) const noexcept;

    void abort() noexcept;
    bool is_aborted() const noexcept;
    std::uint32_t abort_flag_value() const noexcept;

    bool host_barrier_wait() noexcept;
    Status run(const std::function<Status(std::uint32_t)>& fn);
    void run_throwing(
        const std::function<void(int)>& fn,
        const std::function<void()>& on_reset = {},
        const std::function<void()>& on_abort = {});

    std::uint32_t world_size() const noexcept { return world_size_; }
    std::uint32_t ring_slots() const noexcept { return ring_slots_; }
    std::uint32_t max_barriers() const noexcept { return max_barriers_; }
    const std::vector<int>& devices() const noexcept { return devices_; }
    bool initialized() const noexcept { return initialized_; }

 private:
    std::vector<int> devices_;
    std::uint32_t world_size_ = 1u;
    std::uint32_t ring_slots_ = 4u;
    std::uint32_t max_barriers_ = 4096u;
    bool bind_hip_device_ = true;
    bool initialized_ = false;
    std::uint32_t* abort_word_ = nullptr;
    std::uint32_t local_abort_word_ = 0u;
    std::array<std::uint32_t, kMaxTpRanks> ring_cursor_{};
    std::array<std::uint32_t, kMaxTpRanks> barrier_cursor_{};
    std::function<void()> on_abort_;
    runtime::RankWorkerPool pool_{};
};

}
