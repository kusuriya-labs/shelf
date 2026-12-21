#include <shelf/engine/tp/p2p_ring.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace {

using namespace shelf;
using namespace shelf::engine::tp;

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void test_cursors_and_abort() {
    P2pRingGroup group;
    P2pRingConfig cfg;
    cfg.devices = {0, 1};
    cfg.ring_slots = 4u;
    cfg.max_barriers = 3u;
    cfg.bind_hip_device = false;
    require(group.init(cfg).ok(), "init 2-rank group");
    require(group.world_size() == 2u, "world_size == 2");

    require(group.next_ring_slot(0u) == 0u, "slot 0");
    require(group.next_ring_slot(0u) == 1u, "slot 1");
    require(group.next_ring_slot(0u) == 2u, "slot 2");
    require(group.next_ring_slot(0u) == 3u, "slot 3");
    require(group.next_ring_slot(0u) == 0u, "slot wraps to 0");
    require(group.ring_cursor(0u) == 5u, "ring cursor counts monotonically");

    require(group.next_barrier_id(1u) == 0u, "barrier 0");
    require(group.next_barrier_id(1u) == 1u, "barrier 1");
    require(group.next_barrier_id(1u) == 2u, "barrier 2");
    require(group.next_barrier_id(1u) == 0u, "barrier wraps");
    require(group.barrier_cursor(1u) == 4u, "barrier cursor");

    group.reset_cursors(0u);
    require(group.ring_cursor(0u) == 0u && group.barrier_cursor(0u) == 0u, "reset_cursors");

    std::uint32_t external_abort = 0u;
    group.bind_abort_word(&external_abort);
    require(!group.is_aborted(), "not aborted initially");
    group.abort();
    require(group.is_aborted() && external_abort == 1u, "abort sets external word");

    std::atomic<std::uint32_t> visited{0u};
    require(group.run([&](std::uint32_t rank) {
        visited.fetch_add(1u << rank, std::memory_order_relaxed);
        if (!group.host_barrier_wait()) {
            return Status::invalid_state("barrier failed", __FILE__, __LINE__);
        }
        return Status::make_ok();
    }).ok(), "run 2-rank barrier");
    require(visited.load() == 3u, "both ranks ran");

    SyncBarrier barrier(2);
    bool caught = false;
    try {
        group.run_throwing(
            [&](int rank) {
                if (rank == 1) {
                    throw std::runtime_error("rank1 failure");
                }
                barrier.arrive_and_wait();
            },
            [&]() { barrier.reset(); },
            [&]() { barrier.abort(); });
    } catch (const std::runtime_error& e) {
        caught = std::string_view(e.what()) == "rank 1: rank1 failure";
    }
    require(caught, "run_throwing propagates worker exception and unblocks rank 0");

    require(group.shutdown().ok() && !group.initialized(), "shutdown");
}

}

int main() try {
    test_cursors_and_abort();
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "test_p2p_ring_group_cpu failed: %s\n", error.what());
    return 1;
}
