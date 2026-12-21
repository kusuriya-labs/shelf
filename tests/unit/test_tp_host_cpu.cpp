#include <shelf/components/tp/abortable_barrier.h>
#include <shelf/components/tp/pcie_topology.h>
#include <shelf/components/tp/rank_worker_pool.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

void test_abortable_barrier() {
    shelf::runtime::AbortableBarrier barrier(4u);
    std::atomic<int> passed{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&]() {
            for (int r = 0; r < 200; ++r) {
                if (barrier.arrive_and_wait()) ++passed;
            }
        });
    }
    for (auto& th : threads) th.join();
    check(passed.load() == 800, "4 threads passed 200 barrier rounds");

    std::atomic<bool> unblocked{false};
    std::thread waiter([&]() {
        unblocked.store(!barrier.arrive_and_wait());
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    barrier.abort();
    waiter.join();
    check(unblocked.load(), "abort unblocks waiting thread with false");

    barrier.reset();
    shelf::runtime::AbortableBarrier single(1u);
    check(single.arrive_and_wait(), "single participant barrier passes");
}

void test_rank_worker_pool() {
    const std::vector<int> single_devs = {0};
    shelf::runtime::RankWorkerPool single_pool(single_devs, {}, false);
    std::atomic<int> calls{0};
    auto st = single_pool.run([&](std::uint32_t r) {
        calls.fetch_add(static_cast<int>(r + 1u));
        return shelf::Status::make_ok();
    });
    check(st.ok() && calls.load() == 1, "single rank run ok");

    const std::vector<int> quad_devs = {0, 1, 2, 3};
    std::atomic<int> abort_count{0};
    shelf::runtime::RankWorkerPool quad_pool(
        quad_devs, [&]() { abort_count.fetch_add(1); }, false);
    std::atomic<int> sum{0};
    st = quad_pool.run([&](std::uint32_t r) {
        if (!quad_pool.host_barrier_wait()) {
            return shelf::Status::invalid_state("barrier aborted", __FILE__, __LINE__);
        }
        sum.fetch_add(static_cast<int>(r + 1u));
        return shelf::Status::make_ok();
    });
    check(st.ok() && sum.load() == 10 && abort_count.load() == 0, "4-rank run + barrier ok");

    st = quad_pool.run([&](std::uint32_t r) {
        if (r == 2u) {
            return shelf::Status::invalid_argument("rank 2 failed", __FILE__, __LINE__);
        }
        (void)quad_pool.host_barrier_wait();
        return shelf::Status::make_ok();
    });
    check(!st.ok() && st.message().find("rank 2 failed") != std::string::npos &&
              abort_count.load() >= 1,
          "worker failure triggers on_abort and unblocks peers");

    st = quad_pool.run([&](std::uint32_t r) {
        if (r == 1u) throw std::runtime_error("boom from rank 1");
        (void)quad_pool.host_barrier_wait();
        return shelf::Status::make_ok();
    });
    check(!st.ok() && st.message().find("boom from rank 1") != std::string::npos,
          "worker exception captured cleanly without deadlock");

    quad_pool.shutdown();
    quad_pool.shutdown();
}

void test_pcie_topology_and_transport() {
    const std::array<std::string, 4u> pair02 = {
        "/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:00.0",
        "/sys/devices/pci0000:40/0000:40:01.0/0000:41:00.0/0000:42:00.0",
        "/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:03:00.0",
        "/sys/devices/pci0000:40/0000:40:01.0/0000:41:00.0/0000:43:00.0",
    };
    const auto topo = shelf::runtime::resolve_switch_topology_4(pair02);
    check(topo.symmetric, "symmetric 2-switch topology detected");
    check(topo.intra[0] == 2u && topo.intra[2] == 0u &&
              topo.intra[1] == 3u && topo.intra[3] == 1u,
          "intra pairs resolved (0,2)-(1,3)");
    check(topo.switch_id[0] == topo.switch_id[2] && topo.switch_id[1] == topo.switch_id[3] &&
              topo.switch_id[0] != topo.switch_id[1],
          "switch ids assigned per pair");

    const std::array<std::string, 4u> empty{};
    check(!shelf::runtime::resolve_switch_topology_4(empty).symmetric, "empty paths non-symmetric");

    check(shelf::runtime::select_reduce_transport(true, true, false) ==
              shelf::runtime::ReduceTransport::Push,
          "push + source_access -> Push");
    check(shelf::runtime::select_reduce_transport(true, false, true) ==
              shelf::runtime::ReduceTransport::Host,
          "push + no source_access -> Host");
    check(shelf::runtime::select_reduce_transport(false, false, true) ==
              shelf::runtime::ReduceTransport::Peer,
          "no push + dest_access -> Peer");
    check(shelf::runtime::select_reduce_transport(false, true, false) ==
              shelf::runtime::ReduceTransport::Host,
          "no push + no dest_access -> Host");
}

}

int main() {
    test_abortable_barrier();
    test_rank_worker_pool();
    test_pcie_topology_and_transport();
    if (g_fail != 0) {
        std::printf("FAILED: %d checks\n", g_fail);
        return 1;
    }
    std::printf("PASS test_tp_host_cpu\n");
    return 0;
}
